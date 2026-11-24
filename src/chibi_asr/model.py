"""The network: log-mel -> two 3x3 stride-2 convolutions (40 ms frames) -> Conformer blocks -> a kana CTC head, a
display CTC head, and an attention decoder for the display form on the same encoder output.

One set of weights serves whole utterances and streaming: attention takes a chunk mask (the current chunk and some
past chunks) and the depthwise convolution looks only at the past. Positions enter attention through RoPE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import audio as A


def subsampled(frames):
    """Log-mel frames -> encoder frames (two unpadded 3x3 convolutions with stride 2)."""
    t = torch.clamp((frames - 3) // 2 + 1, min=0)
    return torch.clamp((t - 3) // 2 + 1, min=0)


def rope(x, base):
    """Rotate the two halves of x (B, H, T, dh) by position."""
    half = x.shape[-1] // 2
    freqs = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * freqs
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).type_as(x)


def attention_mask(n, t, chunk=0, left=0):
    """(B, 1, T, T), True where a frame may look: everything when chunk is 0, otherwise its own chunk and `left` past
    chunks (all past chunks when left is 0). Padding is never seen, and every row sees itself."""
    idx = torch.arange(t, device=n.device)
    valid = idx[None, :] < n[:, None]
    if chunk > 0:
        c = idx // chunk
        allowed = c[None, :] <= c[:, None]
        if left > 0:
            allowed = allowed & (c[None, :] >= c[:, None] - left)
    else:
        allowed = torch.ones(t, t, dtype=torch.bool, device=n.device)
    mask = (allowed[None] & valid[:, None, :]) | torch.eye(t, dtype=torch.bool, device=n.device)[None]
    return mask[:, None]


def valid_frames(n, t, dtype):
    return (torch.arange(t, device=n.device)[None, :] < n[:, None]).unsqueeze(-1).to(dtype)


class Fbank(nn.Module):
    """Log-mel normalised by the mean and std gathered at the start of training."""

    def __init__(self, audio):
        super().__init__()
        self.audio = audio
        self.register_buffer("window", torch.hann_window(audio.window), persistent=False)
        self.register_buffer("filters", A.mel_filters(audio), persistent=False)
        self.register_buffer("mean", torch.zeros(audio.n_mels))
        self.register_buffer("std", torch.ones(audio.n_mels))

    def raw(self, wav):
        return A.log_mel(wav, self.window, self.filters, self.audio)

    def forward(self, wav, lengths):
        """wav (B, N) in -1..1, lengths (B,) in samples -> (B, T, n_mels) and the frames of each row."""
        return (self.raw(wav) - self.mean) / self.std, A.frames_of(lengths, self.audio)


class Subsample(nn.Module):
    def __init__(self, n_mels, d, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2)
        f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * f, d)

    def forward(self, x, n):
        x = F.gelu(self.conv2(F.gelu(self.conv1(x.unsqueeze(1)))))
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f)), subsampled(n)


class FeedForward(nn.Module):
    def __init__(self, d, ff, dropout, eps):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, ff)
        self.down = nn.Linear(ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.down(self.drop(F.silu(self.up(self.norm(x))))))


class Attention(nn.Module):
    def __init__(self, d, heads, dropout, eps, base):
        super().__init__()
        self.heads, self.base, self.dropout = heads, base, dropout
        self.norm = nn.LayerNorm(d, eps=eps)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q, self.base), rope(k, self.base), v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.drop(self.out(y.transpose(1, 2).reshape(b, t, d)))


class ConvModule(nn.Module):
    """Causal depthwise convolution; LayerNorm instead of BatchNorm, whose statistics drift when streaming."""

    def __init__(self, d, kernel, dropout, eps):
        super().__init__()
        self.kernel = kernel
        self.norm = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, 2 * d)
        self.depthwise = nn.Conv1d(d, d, kernel, groups=d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.down = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        y = F.glu(self.up(self.norm(x)), dim=-1) * valid
        y = self.depthwise(F.pad(y.transpose(1, 2), (self.kernel - 1, 0))).transpose(1, 2)
        return self.drop(self.down(F.silu(self.norm2(y))))


class Block(nn.Module):
    """A Conformer block without its final LayerNorm: with one, 12 blocks trained by CTC alone never left the empty
    output (6 blocks did), so the encoder ends in a single LayerNorm instead."""

    def __init__(self, net, dropout):
        super().__init__()
        d, eps = net.d, net.norm_eps
        self.ff1 = FeedForward(d, net.ff, dropout, eps)
        self.attn = Attention(d, net.heads, dropout, eps, net.rope_base)
        self.conv = ConvModule(d, net.kernel, dropout, eps)
        self.ff2 = FeedForward(d, net.ff, dropout, eps)

    def forward(self, x, mask, valid):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, mask)
        x = x + self.conv(x, valid)
        return x + 0.5 * self.ff2(x)


class DecoderLayer(nn.Module):
    """Causal self-attention with RoPE, cross-attention to the encoder output, and a feed-forward.

    q and k are layer-normed per head (QK-norm) in both attentions. Without it the cross-attention weights grew without
    bound late in training until attention fixed on one frame, and training collapsed (q.k above 100,000 in the last
    layer, 2026-11)."""

    def __init__(self, net, dropout):
        super().__init__()
        d, eps, dh = net.d, net.norm_eps, net.d // net.heads
        self.heads, self.base, self.dropout = net.heads, net.rope_base, dropout
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.qkv = nn.Linear(d, 3 * d)
        self.self_out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cross_out = nn.Linear(d, d)
        self.ff = FeedForward(d, net.ff, dropout, eps)
        self.drop = nn.Dropout(dropout)
        self.self_q_norm, self.self_k_norm = nn.LayerNorm(dh, eps=eps), nn.LayerNorm(dh, eps=eps)
        self.cross_q_norm, self.cross_k_norm = nn.LayerNorm(dh, eps=eps), nn.LayerNorm(dh, eps=eps)

    def forward(self, y, memory, memory_mask):
        b, u, d = y.shape
        h, dh = self.heads, d // self.heads
        p = self.dropout if self.training else 0.0
        q, k, v = self.qkv(self.norm1(y)).view(b, u, 3, h, dh).permute(2, 0, 3, 1, 4)
        q, k = self.self_q_norm(q), self.self_k_norm(k)
        a = F.scaled_dot_product_attention(rope(q, self.base), rope(k, self.base), v, is_causal=True, dropout_p=p)
        y = y + self.drop(self.self_out(a.transpose(1, 2).reshape(b, u, d)))
        q = self.q(self.norm2(y)).view(b, u, h, dh).transpose(1, 2)
        k, v = self.kv(memory).view(b, memory.shape[1], 2, h, dh).permute(2, 0, 3, 1, 4)
        q, k = self.cross_q_norm(q), self.cross_k_norm(k)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=memory_mask, dropout_p=p)
        y = y + self.drop(self.cross_out(a.transpose(1, 2).reshape(b, u, d)))
        return y + self.ff(y)


class Decoder(nn.Module):
    """Display-form decoder on the encoder output (as in WeNet's U2). Token 0, the CTC blank, marks both the start
    and the end; the output projection shares the token embedding."""

    def __init__(self, n_text, net, dropout):
        super().__init__()
        self.embed = nn.Embedding(n_text, net.d)
        # Shared with the output, so small: N(0, 1) starts the logits at std sqrt(d) = 16, and the loss jumped
        # during text-only pretraining.
        nn.init.normal_(self.embed.weight, std=net.d ** -0.5)
        self.layers = nn.ModuleList(DecoderLayer(net, dropout) for _ in range(net.decoder_layers))
        self.norm = nn.LayerNorm(net.d, eps=net.norm_eps)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, memory, n):
        """tokens (B, U) starting with 0, memory (B, T, d), n (B,) frames -> next-token logits (B, U, V)."""
        memory_mask = (torch.arange(memory.shape[1], device=memory.device)[None, :] < n[:, None])[:, None, None, :]
        y = self.drop(self.embed(tokens))
        for layer in self.layers:
            y = layer(y, memory, memory_mask)
        return self.norm(y) @ self.embed.weight.t()


class ChibiASR(nn.Module):
    def __init__(self, config, dropout=0.0):
        super().__init__()
        net = config.network
        self.fbank = Fbank(config.audio)
        self.subsample = Subsample(config.audio.n_mels, net.d, net.subsample_channels)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(net, dropout) for _ in range(net.encoder_layers))
        self.norm = nn.LayerNorm(net.d, eps=net.norm_eps)
        self.head = nn.Linear(net.d, len(config.kana_tokens))
        self.text_head = nn.Linear(net.d, len(config.text_tokens))
        self.decoder = Decoder(len(config.text_tokens), net, dropout)

    def encode(self, feats, n, chunk=0, left=0, inter=0):
        """feats (B, T, n_mels), n frames -> normed encoder output (B, T', d), frames T', and the normed output of
        block `inter` (None when inter is 0)."""
        x, n = self.subsample(feats, n)
        x = self.drop(x)
        mask = attention_mask(n, x.shape[1], chunk, left)
        valid = valid_frames(n, x.shape[1], x.dtype)
        middle = None
        for k, block in enumerate(self.blocks, 1):
            x = block(x, mask, valid)
            if k == inter:
                middle = self.norm(x)
        return self.norm(x), n, middle

    def top(self, x, n, k):
        """Only the top k blocks and the final norm (for text injection through KanaInput)."""
        mask = attention_mask(n, x.shape[1])
        valid = valid_frames(n, x.shape[1], x.dtype)
        for block in self.blocks[len(self.blocks) - k:]:
            x = block(x, mask, valid)
        return self.norm(x)

    def kana_log_probs(self, x):
        return self.head(x).float().log_softmax(-1)

    def text_log_probs(self, x):
        return self.text_head(x).float().log_softmax(-1)


class KanaInput(nn.Module):
    """Training only: lets text-only pairs (kana, display) train with the audio (as in JOIST). Kana are embedded at
    2-4 frames each (near the encoder's 25 Hz), some frames are replaced by a learned mask value, `pre` new blocks run,
    and ChibiASR.top carries on with the encoder's top blocks into the same heads and decoder."""

    def __init__(self, n_kana, net, dropout, pre):
        super().__init__()
        self.embed = nn.Embedding(n_kana, net.d)
        self.mask = nn.Parameter(torch.zeros(net.d))
        self.blocks = nn.ModuleList(Block(net, dropout) for _ in range(pre))

    def forward(self, ids, frames, mask_prob=0.0):
        """ids (B, T) kana already repeated per frame, frames (B,) -> (B, T, d)."""
        x = self.embed(ids)
        b, t = ids.shape
        if self.training and mask_prob > 0:
            x = torch.where(torch.rand(b, t, 1, device=ids.device) < mask_prob, self.mask.to(x.dtype), x)
        mask = attention_mask(frames, t)
        valid = valid_frames(frames, t, x.dtype)
        for block in self.blocks:
            x = block(x, mask, valid)
        return x
