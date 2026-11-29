import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from env import AttrDict
from models.model import MPNet

def mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    win = torch.hann_window(win_size, device=y.device)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=win, center=center, pad_mode="reflect", normalized=False, return_complex=True)
    spec = torch.view_as_real(spec)
    mag = torch.pow(torch.sqrt(spec.pow(2).sum(-1) + 1e-9), compress_factor)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com

def mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    win = torch.hann_window(win_size, device=com.device)
    return torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=win, center=center)

class MPSENetEnhancer:
    def __init__(self, ckpt_path=None, config_path=None, device=None, max_peak=0.99):
        root = Path(__file__).resolve().parent
        self.ckpt_path = Path(ckpt_path) if ckpt_path else (root / "checkpoints" / "mp_senet_ft_best.pt")
        self.config_path = Path(config_path) if config_path else (root / "checkpoints" / "config.json")
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_peak = float(max_peak)
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.h = AttrDict(json.loads(f.read()))
        self.model = MPNet(self.h).to(self.device)
        state = torch.load(str(self.ckpt_path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["generator"] if isinstance(state, dict) and "generator" in state else state)
        self.model.eval()

    @torch.inference_mode()
    def enhance(self, noisy_waveform):
        is_tensor = isinstance(noisy_waveform, torch.Tensor)
        wav = noisy_waveform.detach().to(device=self.device, dtype=torch.float32) if is_tensor else torch.from_numpy(np.asarray(noisy_waveform, dtype=np.float32)).to(self.device)
        squeezed = wav.ndim == 2 and wav.shape[0] == 1
        if squeezed: wav = wav.squeeze(0)
        if wav.ndim != 1: raise ValueError(f"1D mono waveform required: {tuple(wav.shape)}")
        orig_len = wav.numel()
        if orig_len == 0: return noisy_waveform
        hop = int(self.h.hop_size)
        pad_len = (hop - (orig_len % hop)) % hop
        wav_pad = F.pad(wav, (0, pad_len)) if pad_len > 0 else wav
        energy = torch.sum(wav_pad ** 2.0)
        norm = torch.sqrt(len(wav_pad) / energy) if energy.item() > 0.0 else torch.tensor(1.0, device=self.device)
        amp, pha, _ = mag_pha_stft((wav_pad * norm).unsqueeze(0), self.h.n_fft, self.h.hop_size, self.h.win_size, self.h.compress_factor)
        amp_g, pha_g, _ = self.model(amp, pha)
        out = (mag_pha_istft(amp_g, pha_g, self.h.n_fft, self.h.hop_size, self.h.win_size, self.h.compress_factor) / norm).squeeze(0)[:orig_len]
        if out.numel() < orig_len: out = F.pad(out, (0, orig_len - out.numel()))
        if out.abs().max() > self.max_peak: out = out * (self.max_peak / out.abs().max())
        out = torch.clamp(out, -1.0, 1.0)
        if squeezed: out = out.unsqueeze(0)
        return out.cpu() if is_tensor else out.cpu().numpy().astype(np.float32)

def load_model(device=None):
    return MPSENetEnhancer(device=device)
