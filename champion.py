"""Inference-only deployment of the fixed MP/GRE/Zip champion."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import istft, stft
from torch import nn
from torch.nn import Dropout, GRU, LayerNorm, Linear
from torch.nn import functional as F

from mp_senet import V6MPNet

ROOT = Path(__file__).resolve().parent
SAMPLES = 48000
RATE = 16000
WEIGHTS = np.array(((.5, .25, .25), (.25, .25, .5), (.25, .25, .5)), dtype=np.float32)
EPS = 1e-10
PAD = 512


def band_masks(size):
    frequency = rfftfreq(size, 1 / RATE)
    low_transition = np.clip((frequency - 350) / (650 - 350), 0, 1)
    high_transition = np.clip((frequency - 2600) / (3400 - 2600), 0, 1)
    low = .5 - .5 * np.cos(np.pi * low_transition)
    high = .5 - .5 * np.cos(np.pi * high_transition)
    return np.stack((1 - low, low - high, high)).astype(np.float32)


def blend_waveforms(waves):
    """Apply the audited band mix and 50% magnitude correction."""
    if waves.shape != (3, SAMPLES) or waves.dtype != np.float32 or not np.isfinite(waves).all():
        raise ValueError('Expected three finite float32 waveforms of 48000 samples')
    padded = np.pad(waves, ((0, 0), (PAD, PAD)), mode='reflect')
    size = padded.shape[-1]
    bands = irfft(band_masks(size)[:, None, :] * rfft(padded, axis=-1)[None, :, :],
                  n=size, axis=-1)[..., PAD:-PAD]
    bands = np.ascontiguousarray(bands, dtype=np.float32)
    mp, gre, zip_audio = waves
    anchor = .25 * mp + .25 * gre + .5 * zip_audio
    delta = WEIGHTS - np.array((.25, .25, .5), dtype=np.float32)
    anchor = np.asarray(anchor + np.einsum('bm,bmn->n', delta, bands, optimize=False),
                        dtype=np.float32)
    transform = dict(fs=RATE, window='hann', nperseg=512, noverlap=384, nfft=512)
    spectra = stft(waves, **transform, boundary='zeros', padded=True, axis=-1)[2].astype(
        np.complex64, copy=False
    )
    anchor_spectrum = stft(anchor, **transform, boundary='zeros', padded=True, axis=-1)[2].astype(
        np.complex64, copy=False
    )
    phase_scale = np.abs(anchor_spectrum)
    phase = np.divide(anchor_spectrum, phase_scale, out=np.zeros_like(anchor_spectrum),
                      where=phase_scale > EPS)
    weights = (WEIGHTS.T @ band_masks(512))[:, :, None]
    magnitude = np.sum(weights * np.abs(spectra), axis=0)
    target = np.where(np.abs(phase) > EPS, magnitude * phase, anchor_spectrum)
    change = istft((target - anchor_spectrum).astype(np.complex64), **transform,
                   input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2)[1]
    return np.asarray(anchor + .5 * change[:SAMPLES].astype(np.float32), dtype=np.float32)


def apply_low_snr_residual(anchor, original_mp, trained_mp):
    mixed = anchor + .25 * (trained_mp - original_mp)
    scale = np.float32(.99 / max(.99, float(np.abs(mixed).max())))
    return mixed * scale


def verify_assets():
    manifest = json.loads((ROOT / 'checkpoints/champion-assets.json').read_text(encoding='utf-8'))
    for relative, expected in manifest.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing {relative}. Initialize the pinned Git submodule as shown in README.')
        contents = path.read_bytes()
        if relative.startswith('vendor/gre-net/') and path.suffix in {'.py', '.json'}:
            contents = contents.replace(b'\r\n', b'\n')
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f'Checkpoint or upstream file hash does not match: {relative}')


def load_definitions(path, namespace, names=None):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    definitions = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and (names is None or node.name in names)]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)


class ChampionEnhancer:
    def __init__(self, device='cpu', *, low_snr=False):
        verify_assets()
        self.device = torch.device(device)
        self.mp = V6MPNet('mp_dns', ROOT / 'vendor/mp-senet', pretrained=False)
        mp_state = torch.load(ROOT / 'checkpoints/mp_dns_epoch0.pt', map_location='cpu', weights_only=True)
        self.mp.load_state_dict(mp_state, strict=True)
        self.mp.to(self.device).eval().requires_grad_(False)
        self.low_snr = None
        if low_snr:
            model = V6MPNet('mp_dns', ROOT / 'vendor/mp-senet', pretrained=False)
            state = torch.load(ROOT / 'checkpoints/mp_low_snr_dec10.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            self.low_snr = model.to(self.device).eval().requires_grad_(False)


        root = ROOT / 'vendor/gre-net'
        gre_namespace = dict(torch=torch, np=np, F=F, nn=nn, GRU=GRU, Linear=Linear,
                             LayerNorm=LayerNorm, Dropout=Dropout, math=math,
                             __name__='pinned_gre_net')
        load_definitions(root / 'models/transformer.py', gre_namespace)
        load_definitions(root / 'models/model.py', gre_namespace)
        load_definitions(root / 'dataset.py', gre_namespace, {'mag_pha_stft', 'mag_pha_istft'})
        self.gre_stft = gre_namespace['mag_pha_stft']
        self.gre_istft = gre_namespace['mag_pha_istft']
        config = json.loads((root / 'checkpoints/config.json').read_text(encoding='utf-8'))
        self.gre_transform = (config['n_fft'], config['hop_size'], config['win_size'], config['compress_factor'])
        self.gre = gre_namespace['MPNet'](SimpleNamespace(**config))
        gre_state = torch.load(root / 'checkpoints/g_dns_best', map_location='cpu', weights_only=True)
        self.gre.load_state_dict(gre_state['generator'], strict=True)
        self.gre.to(self.device).eval().requires_grad_(False)

        from modelscope.models.audio.ans.zipenhancer import ZipenhancerDecorator
        zip_path = ROOT / 'checkpoints/zipenhancer'
        zip_config = json.loads((zip_path / 'configuration.json').read_text(encoding='utf-8'))['model']
        zip_config.pop('type')
        self.zip = ZipenhancerDecorator(str(zip_path), **zip_config)
        self.zip.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def enhance_window(self, samples):
        if not np.any(samples):
            return samples.copy()
        audio = torch.from_numpy(samples.copy()).float().unsqueeze(0).to(self.device)
        mp = self.mp(audio)
        factor = torch.sqrt(audio.shape[-1] / audio.square().sum())
        magnitude, phase, _ = self.gre_stft(audio * factor, *self.gre_transform)
        magnitude, phase, _ = self.gre(magnitude, phase)
        gre = self.gre_istft(magnitude, phase, *self.gre_transform) / factor
        zip_audio = self.zip({'noisy': audio})['wav_l2']
        waves = np.stack([wave.squeeze().cpu().float().numpy() for wave in (mp, gre, zip_audio)])
        anchor = blend_waveforms(waves)
        if self.low_snr is None:
            return anchor
        trained_mp = self.low_snr(audio).squeeze(0).cpu().numpy()
        return apply_low_snr_residual(anchor, waves[0], trained_mp)

    def enhance(self, samples):
        if len(samples) == SAMPLES:
            return self.enhance_window(samples)
        segments = []
        for offset in range(0, len(samples), SAMPLES):
            chunk = samples[offset:offset + SAMPLES]
            padded = np.pad(chunk, (0, SAMPLES - len(chunk)))
            segments.append(self.enhance_window(padded)[:len(chunk)])
        return np.concatenate(segments)
