"""Offline WAV-to-WAV inference for the 2026 challenge."""
import argparse
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from enhancer import MPSENetEnhancer


def wavs(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.wav')


def resample(x, src, dst):
    if src == dst:
        return x
    g = gcd(src, dst)
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def enhance_file(model, src, dst):
    audio, sr = sf.read(src, dtype='float32', always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {src}')
    result = []
    for channel in audio.T:
        x = resample(channel, sr, 16000)
        # Reflect-padded STFT requires more than 200 samples.
        n = len(x)
        x = np.pad(x, (0, max(0, 201-n)))
        y = model.enhance(x)[:n]
        y = resample(y, 16000, sr)
        y = np.pad(y[:len(audio)], (0, max(0, len(audio)-len(y))))
        if not np.isfinite(y).all():
            raise ValueError(f'Nonfinite output: {src}')
        result.append(y)
    sf.write(dst, np.stack(result, axis=1), sr, subtype='PCM_16')
    info = sf.info(dst)
    if (info.samplerate, info.channels, info.frames) != (sr, audio.shape[1], len(audio)):
        raise RuntimeError(f'Output format mismatch: {dst}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir', default='input')
    p.add_argument('--output_dir', default='output')
    p.add_argument('--ckpt_path', default=None)
    p.add_argument('--config_path', default=None)
    p.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    p.add_argument('--cpu_threads', type=int, default=2)
    args = p.parse_args()
    src, dst = Path(args.input_dir).resolve(), Path(args.output_dir).resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        p.error('Input and output directories must be disjoint.')
    files = wavs(src)
    if not files:
        raise FileNotFoundError(f'No WAV files in {src}')
    names = [f.name.casefold() for f in files]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate WAV basenames cannot be flattened safely.')
    if wavs(dst):
        raise ValueError('Output directory already contains WAV files. Use an empty directory.')
    dst.mkdir(parents=True, exist_ok=True)
    if args.cpu_threads < 1:
        p.error('--cpu_threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    model = MPSENetEnhancer(ckpt_path=args.ckpt_path, config_path=args.config_path,
                            device=None if args.device == 'auto' else args.device)
    for i, f in enumerate(files, 1):
        enhance_file(model, f, dst / f.name)
        print(f'[{i}/{len(files)}] {f.name}', flush=True)
    if {f.name for f in wavs(dst)} != {f.name for f in files}:
        raise RuntimeError('Output filename mismatch')
    print(f'Done: {len(files)} files saved to {dst}')


if __name__ == '__main__':
    main()
