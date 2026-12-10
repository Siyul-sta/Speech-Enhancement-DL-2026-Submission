"""Exercise the real checkpoint without requiring user recordings."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as td:
    inp, out = Path(td)/'input', Path(td)/'output'
    (inp/'nested').mkdir(parents=True)
    rng = np.random.default_rng(42)
    t = np.arange(48000)/16000
    audio = .1*np.sin(2*np.pi*220*t)+.025*rng.normal(size=len(t))
    sf.write(inp/'nested'/'noisy.WAV', audio, 16000)
    sf.write(inp/'silence.wav', np.zeros(48000), 16000)
    subprocess.run([sys.executable, str(ROOT/'run_inference.py'), '--input_dir', str(inp), '--output_dir', str(out), '--device', 'cpu'], cwd=ROOT, check=True)
    assert {p.name for p in out.iterdir()} == {'noisy.WAV', 'silence.wav'}
    for f in out.iterdir():
        y, sr = sf.read(f, always_2d=True)
        assert sr == 16000 and y.shape == (48000, 1) and np.isfinite(y).all(), f
        if f.name == 'silence.wav':
            assert not np.any(y), f
    print('PASS: 2 files, filenames, 16 kHz, mono, 48000 samples, finite audio')
