"""Train chibi-asr in one run: ReazonSpeech and Common Voice audio, with Wikipedia sentences injected through the kana
input layer. The constants below are the released model's settings, for 4 GPUs under torchrun (each reads its own
batch of --batch-seconds and gradients are averaged); the flags set only the data, the network's shape, the batch and
the bookkeeping. On Modal, modal/app.py runs it.

Every --eval-every steps the EMA weights are evaluated and written as the checkpoint folder <out>/<step>; every
--save-every steps <out>/resume.pt keeps what a stopped run needs, and a run that finds it there continues from it.
`chibi-asr checkpoint` writes the EMA weights kept in a resume.pt as a checkpoint folder.
"""
import argparse
import copy
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import audio as A
from . import config as C
from .data import Batches, Table, TextBatches, collate, decoder_io, is_valid, load_eval, load_sources, load_text_pairs
from .evaluate import quick
from .infer import ctc_greedy
from .model import ChibiASR, KanaInput
from .text import KANA_TOKENS, load_vocab

LR, WARMUP, EMA, DROPOUT, SEED = 2.8e-3, 2000, 0.996, 0.1, 0
SKIP_GRAD = 4.0                 # skip the update when the gradient norm exceeds this times its running mean
TEXT_WEIGHT, ATT_WEIGHT, INTER_CTC = 0.5, 1.0, 0.3        # display CTC, decoder, kana CTC on the middle block
LABEL_SMOOTHING, MAX_TEXT, MAX_SECONDS = 0.1, 200, 20
STREAM_PROB = 0.5               # share of batches trained with a chunk mask
QUIET, REVERB, NOISE, BAND = 0.5, 0.3, 0.4, 0.2
TEXT_PATH_WEIGHT, INJECT_LAYERS, INJECT_PRE, INJECT_MASK = 0.5, 4, 2, 0.1
# The text path's weight rises from 0.01 to 1 over these steps: under Adam the new kana input layer learns as fast at
# any weight, while the shared blocks and the decoder see its untrained gradients only weakly at first.
INJECT_RAMP = 1000
TEXT_NOISE_PROB, TEXT_NOISE_RATE = 0.5, 0.1
VALID_SIZE, EVAL_LIMIT, GROUP_HOURS = 1000, 1000, 100


def parse(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True, help="the checkpoints' name")
    ap.add_argument("--credits", type=Path, required=True, help="JSON list of the training data's credits")
    ap.add_argument("--index", required=True, help="index folder or comma-separated patterns of the main audio")
    ap.add_argument("--tars", type=Path, required=True)
    ap.add_argument("--mix", action="append", default=[],
                    help="index:tars:weight, another audio source and the share of batches taken from it")
    ap.add_argument("--text-data", required=True, help="text pairs, a folder or a pattern of jsonl(.gz)")
    ap.add_argument("--text-vocab", type=Path, required=True, help="the display vocabulary (JSON with tokens)")
    ap.add_argument("--eval", action="append", default=[], help="name=npz, evaluated with the held-out audio")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--kernel", type=int, default=15)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--dec-layers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-seconds", type=float, default=1200, help="padded audio per batch and GPU")
    ap.add_argument("--text-kana-budget", type=int, default=8000, help="kana per text batch")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    return ap.parse_args(argv)


def checkpoint(resume, folder):
    """A resume.pt -> the checkpoint folder of its EMA weights."""
    kept = torch.load(resume, map_location="cpu", weights_only=False)
    C.write(folder, C.from_dict(kept["config"]), kept["ema"])


def main(argv):
    args = parse(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    dist = None
    if world > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    resume_path = args.out / "resume.pt"
    start = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)["step"] if resume_path.exists() else 0
    # Seeded by the starting step too: a continued run with the first run's seed replays its batches.
    base_seed = SEED + 100003 * start
    random.seed(base_seed + rank)
    np.random.seed(base_seed + rank)
    torch.manual_seed(SEED)

    def log(message):
        if rank == 0:
            print(message, flush=True)
            with open(args.out / "train.log", "a") as f:
                f.write(message + "\n")

    # ---------- data ----------
    text_tokens = load_vocab(args.text_vocab)
    t0 = time.time()
    pairs = load_text_pairs(args.text_data, KANA_TOKENS, text_tokens)      # before the index; see load_text_pairs
    log(f"text pairs {len(pairs[1]) - 1:,} ({time.time() - t0:.0f} s)")
    sources = [(args.index, args.tars, None)] + [(s, t, float(w)) for s, t, w in (m.rsplit(":", 2) for m in args.mix)]
    rows, tar_paths = load_sources(sources)
    kana_id = {c: i for i, c in enumerate(KANA_TOKENS)}
    rows = [r for r in rows if all(c in kana_id for c in r["target"]) and r["samples"] <= MAX_SECONDS * 16000]
    table = Table(rows, tar_paths, kana_id, {c: i for i, c in enumerate(text_tokens)})
    valid = [i for i, r in enumerate(rows) if r["src"] == 0 and is_valid(r["name"])][:VALID_SIZE]
    held = set(valid)
    train = [i for i in range(len(rows)) if i not in held and table.fits(i)]
    hours = table.samples[train].sum() / 16000 / 3600
    by_source = [[i for i in train if table.src[i] == k] for k in range(len(sources))]
    pools = [(by_source[0], 1 - sum(w for *_, w in sources[1:]))] + [(by_source[k], sources[k][2])
                                                                       for k in range(1, len(sources))]
    log(f"rows {len(rows):,}, train {len(train):,} ({hours:.0f} h), valid {len(valid)}; "
        + ", ".join(f"source {k}: {len(ix):,} rows, weight {w:.2f}" for k, (ix, w) in enumerate(pools)))
    sets = {}
    if rank == 0:
        if valid:
            sets["valid"] = ([table[i][0] for i in valid], [table.targets[i] for i in valid],
                             [table.texts[i] for i in valid])
        for spec in args.eval:
            name, path = spec.split("=", 1)
            sets[name] = load_eval(path, EVAL_LIMIT)
    table.files = {}
    del rows
    import gc
    gc.collect()
    gc.freeze()        # keeps the workers' garbage collection off the parent's objects (copy on write)
    loader = torch.utils.data.DataLoader(table, batch_sampler=Batches(table, pools, args.batch_seconds, GROUP_HOURS),
                                         collate_fn=collate, num_workers=args.workers,
                                         pin_memory=torch.cuda.is_available(),
                                         prefetch_factor=4 if args.workers else None,
                                         persistent_workers=args.workers > 0)
    stream = iter(loader)

    # ---------- model ----------
    network = C.Network(d=args.d, heads=args.heads, ff=args.ff, kernel=args.kernel, subsample_channels=args.channels,
                        encoder_layers=args.layers, decoder_layers=args.dec_layers, rope_base=10000.0, norm_eps=1e-5)
    credits = json.loads(args.credits.read_text(encoding="utf-8"))
    config = lambda: C.Config(format=C.FORMAT, model=C.MODEL, name=args.name, version=datetime.date.today().isoformat(),
                              license=C.LICENSE, source=C.source(), data=credits, audio=C.AUDIO, network=network,
                              kana_tokens=KANA_TOKENS, text_tokens=text_tokens, unknown="□", stream=C.STREAM,
                              decoding=C.DECODING)
    shape = config()
    model = ChibiASR(shape, DROPOUT).to(device)
    kana_input = KanaInput(len(KANA_TOKENS), network, DROPOUT, INJECT_PRE).to(device)
    log(f"parameters {sum(p.numel() for p in model.parameters()):,}, kana input "
        f"{sum(p.numel() for p in kana_input.parameters()):,}, network {network}")
    if device.type == "cuda":
        # FFT plans per batch length each hold cuFFT workspace; with the default cache, cuFFT failed to get workspace
        # after an evaluation (CUFFT_INTERNAL_ERROR, 2026-11).
        torch.backends.cuda.cufft_plan_cache.max_size = 8
    if not resume_path.exists():                  # log-mel mean and std from 50 training batches
        total = torch.zeros(C.AUDIO.n_mels, device=device, dtype=torch.float64)
        squares, count = torch.zeros_like(total), 0
        for _ in range(50):
            wav, lengths = next(stream)[:2]
            x = model.fbank.raw(wav.to(device).float() / 32768)
            keep = torch.arange(x.shape[1], device=device)[None, :] < A.frames_of(lengths.to(device), C.AUDIO)[:, None]
            v = x[keep].double()
            total += v.sum(0)
            squares += (v ** 2).sum(0)
            count += len(v)
        mean = total / count
        model.fbank.mean.copy_(mean.float())
        model.fbank.std.copy_((squares / count - mean ** 2).sqrt().float())
    params = list(model.parameters()) + list(kana_input.parameters())
    if world > 1:                                 # rank 0's weights and log-mel statistics everywhere
        with torch.no_grad():
            for t in params + list(model.buffers()):
                dist.broadcast(t, 0)
        log(f"distributed: {world} GPUs, global batch {args.batch_seconds * world:.0f} s")
    torch.manual_seed(base_seed + 1000 + rank)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, betas=(0.9, 0.98), fused=device.type == "cuda")
    schedule = lambda s: min(1.0, (s + 1) / WARMUP) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    seen, first = 0.0, 1
    if resume_path.exists():
        r = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(r["state"])
        kana_input.load_state_dict(r["kana_input"])
        ema.load_state_dict(r["ema"])
        optimizer.load_state_dict(r["optimizer"])
        scheduler.load_state_dict(r["scheduler"])
        first, seen = r["step"] + 1, r["seen"]
        log(f"resumed from {resume_path} at step {r['step']}")
        del r
    text_batches = TextBatches(device, base_seed + 2000 + rank, pairs=pairs, n_kana=len(KANA_TOKENS),
                               kana_budget=args.text_kana_budget, max_text=MAX_TEXT, noise_prob=TEXT_NOISE_PROB,
                               noise_rate=TEXT_NOISE_RATE)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    ctc = lambda lp, n, y, yl: F.ctc_loss(lp.transpose(0, 1), y, n, yl, blank=0, zero_infinity=True)
    ce = lambda logits, tgt: F.cross_entropy(logits.float().transpose(1, 2), tgt, ignore_index=-100,
                                             label_smoothing=LABEL_SMOOTHING)

    def save_resume(step):
        part = args.out / "resume.pt.part"
        torch.save({"state": model.state_dict(), "kana_input": kana_input.state_dict(), "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step,
                    "seen": seen, "config": C.to_dict(config())}, part)
        if resume_path.exists():    # keep the one before: the latest may be from a run already going wrong
            resume_path.rename(args.out / "resume-prev.pt")
        part.rename(resume_path)

    # ---------- training ----------
    sums = {k: torch.zeros((), device=device) for k in ("loss", "text", "att", "path_att", "path_ctc", "grad", "skipped")}
    grad_avg, grad_max = torch.zeros((), device=device), torch.zeros((), device=device)
    count, waited, began = 0, 0.0, time.time()
    for step in range(first, args.steps + 1):
        t0 = time.time()
        wav, lengths, targets, target_lengths, text_targets, text_lengths = next(stream)
        waited += time.time() - t0
        seen += float(lengths.sum()) / 16000
        wav = wav.to(device, non_blocking=True).float() / 32768
        wav, lengths = A.perturb(wav, lengths.to(device))
        wav, lengths = A.add_quiet(wav, lengths, QUIET)
        # after the quiet parts, so they get room and noise as from a real microphone
        wav = A.band_limit(A.add_noise(A.add_reverb(wav, lengths, REVERB), lengths, NOISE), lengths, BAND)
        feats, n = model.fbank(wav, lengths)
        feats = A.spec_augment(feats, n)
        chunk = left = 0
        if random.random() < STREAM_PROB:
            chunk = random.choice([4, 8, 16, 32])
            left = random.choice([0, max(1, 64 // chunk)])
        inp, tgt = decoder_io([t[:MAX_TEXT] for t in torch.split(text_targets, text_lengths.tolist())])
        targets, target_lengths = targets.to(device), target_lengths.to(device)
        text_targets, text_lengths = text_targets.to(device), text_lengths.to(device)
        with autocast:
            x, n, middle = model.encode(feats, n, chunk, left, inter=args.layers // 2)
            log_probs = model.kana_log_probs(x)
            text_log_probs = model.text_log_probs(x)
            att_loss = ce(model.decoder(inp.to(device), x, n), tgt.to(device))
        loss = ((1 - INTER_CTC) * ctc(log_probs, n, targets, target_lengths)
                + INTER_CTC * ctc(model.kana_log_probs(middle), n, targets, target_lengths))
        text_loss = ctc(text_log_probs, n, text_targets, text_lengths)
        loss = loss + TEXT_WEIGHT * text_loss + ATT_WEIGHT * att_loss
        # text injection: noisy kana -> kana input layer -> top encoder blocks -> decoder and both CTC heads
        src, hn, kana_y, kana_yn, t_inp, t_tgt, text_y, text_yn = text_batches.next()
        with autocast:
            hx = model.top(kana_input(src, hn, INJECT_MASK), hn, INJECT_LAYERS)
            path_att = ce(model.decoder(t_inp, hx, hn), t_tgt)
            path_ctc = ctc(model.kana_log_probs(hx), hn, kana_y, kana_yn) + ctc(model.text_log_probs(hx), hn, text_y,
                                                                               text_yn)
        loss = loss + TEXT_PATH_WEIGHT * min(1.0, max(0.01, step / INJECT_RAMP)) * (path_att + path_ctc)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat)
            flat /= world
            k = 0
            for p, g in zip(params, grads):
                p.grad = flat[k:k + g.numel()].view_as(g)
                k += g.numel()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        # Skip non-finite and sudden large gradients. Every rank sees the same averaged gradient, so they agree;
        # fused AdamW skips the whole step (moments and step count) when found_inf is 1.
        bad = ~torch.isfinite(norm)
        if step - first >= 200:
            bad = bad | (norm > SKIP_GRAD * grad_avg)
        if device.type == "cuda":
            optimizer.found_inf = bad.float()
            optimizer.step()
        elif not bad:              # only fused AdamW takes found_inf; on the CPU, waiting for the value costs little
            optimizer.step()
        sums["grad"] += torch.where(bad, grad_avg, norm)
        grad_avg = torch.where(bad, grad_avg, torch.where(grad_avg == 0, norm, 0.99 * grad_avg + 0.01 * norm))
        grad_max = torch.maximum(grad_max, torch.where(torch.isfinite(norm), norm, grad_max))
        sums["skipped"] += bad.float()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - EMA)
            for be, b in zip(ema.buffers(), model.buffers()):
                be.copy_(b)
        for key, value in (("loss", loss), ("text", text_loss), ("att", att_loss), ("path_att", path_att),
                           ("path_ctc", path_ctc / 2)):
            sums[key] += value.detach()
        count += 1
        if step % 200 == 0 or step in (1, 20, 50, 100):
            elapsed = time.time() - began
            sample = "".join(KANA_TOKENS[c] for c in ctc_greedy(log_probs[0, :int(n[0])].detach()))
            truth = "".join(KANA_TOKENS[c] for c in targets[:int(target_lengths[0])].tolist())
            log(f"step {step} loss {float(sums['loss']) / count:.4f} (display CTC {float(sums['text']) / count:.4f}, "
                f"decoder {float(sums['att']) / count:.4f}, text path decoder {float(sums['path_att']) / count:.4f} "
                f"CTC {float(sums['path_ctc']) / count:.4f}) lr {scheduler.get_last_lr()[0]:.2e} "
                f"grad {float(sums['grad']) / count:.3f}/{float(grad_max):.3f} skipped {int(sums['skipped'])} "
                f"audio {seen / 3600:.1f} h ({seen / hours / 3600:.2f} passes) {seen / elapsed:.0f}x real time, "
                f"waiting for data {waited / elapsed:.0%} | {sample[:24]} | {truth[:24]}")
            for v in sums.values():
                v.zero_()
            grad_max.zero_()
            count = 0
        if (step % args.eval_every == 0 or step == args.steps) and rank == 0:
            results = quick(ema, shape, sets, device, args.batch_seconds)
            log(f"eval step {step} " + " ".join(f"{k} {v:.2%}" for k, v in results.items()))
            C.write(args.out / str(step), config(), ema.state_dict())
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if world > 1 and (step % args.eval_every == 0 or step == args.steps):
            dist.barrier()
        if step % args.save_every == 0 and rank == 0:
            save_resume(step)
    if world > 1:
        dist.destroy_process_group()
