"""The log-mel front end, and the augmentations training applies to batches of audio on the GPU.

Batches are (B, N) float tensors in -1..1 at 16 kHz with the length of each row in samples; rows are zero past their
length.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F


def mel_filters(audio):
    """HTK mel scale from f_min to f_max in n_mels unnormalised triangles -> (n_fft // 2 + 1, n_mels)."""
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, audio.sample_rate / 2, audio.n_fft // 2 + 1)
    points = mel_to_hz(np.linspace(hz_to_mel(audio.f_min), hz_to_mel(audio.f_max), audio.n_mels + 2))
    fb = np.zeros((audio.n_fft // 2 + 1, audio.n_mels), np.float32)
    for m in range(audio.n_mels):
        lo, mid, hi = points[m:m + 3]
        fb[:, m] = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return torch.from_numpy(fb)


def frames_of(samples, audio):
    """Samples -> log-mel frames; windows never reach past the end."""
    return torch.clamp((samples - audio.window) // audio.hop + 1, min=0)


def log_mel(wav, window, filters, audio):
    """(B, N) with N at least one window -> (B, T, n_mels) natural log of mel power."""
    with torch.autocast(wav.device.type, enabled=False):
        spec = torch.fft.rfft(wav.float().unfold(1, audio.window, audio.hop) * window, n=audio.n_fft)
        return torch.log((spec.real ** 2 + spec.imag ** 2) @ filters + audio.log_floor)


# ---------- augmentation ----------

def valid_mask(wav, lengths):
    return torch.arange(wav.shape[1], device=wav.device)[None, :] < lengths[:, None]


def perturb(wav, lengths):
    """Speed 0.9, 1.0 or 1.1 for the whole batch, and a gain of -6..6 dB for each row."""
    factor = random.choice([0.9, 1.0, 1.1])
    if factor != 1.0:
        wav = F.interpolate(wav[:, None], scale_factor=1 / factor, mode="linear", align_corners=False)[:, 0]
        lengths = (lengths.float() / factor).long().clamp(max=wav.shape[1])
    gain = 10 ** (torch.empty(wav.shape[0], 1, device=wav.device).uniform_(-6, 6) / 20)
    return wav * gain, lengths


def add_quiet(wav, lengths, prob):
    """Quiet lead (0..1 s) and tail (0..0.5 s) around a row, with probability prob: digital silence or white noise at
    -80..-40 dBFS. ReazonSpeech clips start with sound at once; without this the model never sees speech begin after
    quiet, as it does from a microphone (m19-medium streamed JSUT at 29% kana errors, 6.5% with 0.25 s of silence)."""
    b, n = wav.shape
    dev = wav.device
    use = torch.rand(b, device=dev) < prob
    lead = (torch.rand(b, device=dev) * 16000 * use).long()
    trail = (torch.rand(b, device=dev) * 8000 * use).long()
    level = 10 ** (torch.empty(b, 1, device=dev).uniform_(-80, -40) / 20)
    level = level * (torch.rand(b, 1, device=dev) > 0.3)
    total = lead + lengths + trail
    width = int(total.max())
    out = torch.randn(b, width, device=dev) * level
    pos = torch.arange(width, device=dev)[None, :] - lead[:, None]
    inside = (pos >= 0) & (pos < lengths[:, None])
    out = torch.where(inside, wav.gather(1, pos.clamp(0, n - 1)), out)
    out = out * (torch.arange(width, device=dev)[None, :] < total[:, None])
    return out, total


def fft_convolve(x, h):
    n = x.shape[1] + h.shape[1] - 1
    size = 1 << (n - 1).bit_length()
    return torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(h, size), size)[:, :x.shape[1]]


def add_reverb(wav, lengths, prob):
    """A computed room: the direct sound plus exponentially decaying noise (RT60 0.15..0.8 s) at a direct-to-reverb
    ratio of 0..15 dB, scaled back to the row's level."""
    b, dev = wav.shape[0], wav.device
    use = torch.rand(b, device=dev) < prob
    if not use.any():
        return wav
    t = torch.arange(12000, device=dev, dtype=torch.float32) / 16000
    rt60 = torch.empty(b, 1, device=dev).uniform_(0.15, 0.8)
    tail = torch.randn(b, len(t), device=dev) * torch.exp(-6.9 * t[None] / rt60)
    tail[:, :16] = 0
    ratio = 10 ** (torch.empty(b, 1, device=dev).uniform_(0, 15) / 10)
    tail = tail / (tail.pow(2).sum(1, keepdim=True).sqrt() * ratio.sqrt())
    tail[:, 0] = 1.0
    wet = fft_convolve(wav, tail)
    level = lambda x: x.pow(2).sum(1, keepdim=True).clamp(min=1e-8).sqrt()
    wet = wet * level(wav) / level(wet)
    return torch.where(use[:, None], wet, wav) * valid_mask(wav, lengths)


def add_noise(wav, lengths, prob):
    """White, pink or brown noise, or babble of three other rows of the batch, at 0..30 dB SNR."""
    b, n = wav.shape
    dev = wav.device
    use = torch.rand(b, device=dev) < prob
    if not use.any():
        return wav
    white = torch.randn(b, n, device=dev)
    spec = torch.fft.rfft(white)
    f = torch.arange(spec.shape[1], device=dev).clamp(min=1).float()
    pink = torch.fft.irfft(spec / f.sqrt(), n)
    brown = torch.fft.irfft(spec / f, n)
    babble = sum(wav[torch.randperm(b, device=dev)].roll(int(torch.randint(0, n, (1,))), 1) for _ in range(3))
    kind = torch.randint(0, 4, (b, 1), device=dev)
    noise = torch.where(kind == 0, white, torch.where(kind == 1, pink, torch.where(kind == 2, brown, babble)))
    mask = valid_mask(wav, lengths)
    power = lambda x: (x.pow(2) * mask).sum(1, keepdim=True) / lengths[:, None].clamp(min=1)
    snr = 10 ** (torch.empty(b, 1, device=dev).uniform_(0, 30) / 10)
    noise = noise * (power(wav) / (power(noise).clamp(min=1e-10) * snr)).sqrt()
    return (wav + noise * use[:, None]) * mask


def band_limit(wav, lengths, prob):
    """A telephone or cheap microphone: low cut at 0..300 Hz, high cut at 3.4..7 kHz."""
    b, n = wav.shape
    dev = wav.device
    use = torch.rand(b, device=dev) < prob
    if not use.any():
        return wav
    spec = torch.fft.rfft(wav)
    freqs = torch.fft.rfftfreq(n, 1 / 16000).to(dev)[None, :]
    low = torch.empty(b, 1, device=dev).uniform_(0, 300)
    high = torch.empty(b, 1, device=dev).uniform_(3400, 7000)
    narrow = torch.fft.irfft(spec * ((freqs >= low) & (freqs <= high)), n)
    return torch.where(use[:, None], narrow, wav) * valid_mask(wav, lengths)


def spec_augment(x, n):
    """Two frequency bands (0..27 wide) and ten time bands (0..5% of the length each) set to the normalised mean 0."""
    b, t, f = x.shape
    dev = x.device
    fw = torch.randint(0, 28, (b, 2, 1), device=dev)
    f0 = (torch.rand(b, 2, 1, device=dev) * (f - fw)).long()
    fr = torch.arange(f, device=dev)[None, None]
    fmask = ((fr >= f0) & (fr < f0 + fw)).any(1)
    tw = (torch.rand(b, 10, 1, device=dev) * 0.05 * n[:, None, None]).long()
    t0 = (torch.rand(b, 10, 1, device=dev) * (n[:, None, None] - tw).clamp(min=1)).long()
    tr = torch.arange(t, device=dev)[None, None]
    tmask = ((tr >= t0) & (tr < t0 + tw)).any(1)
    return x.masked_fill(fmask[:, None, :] | tmask[:, :, None], 0.0)
