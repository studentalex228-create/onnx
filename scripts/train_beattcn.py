#!/usr/bin/env python3
"""KittyTune BeatTCN v6 ULTRA — Temporal U-Net (1500->750->375) + 4x RoPE-Masked MHSA + 3-Teacher Ensemble + Multi-Phase Resume.

Modes:
  --mode label   : Extracts 1/N shard of genre-prioritized clean FMA CC BY/CC0, labels with 3-seed
                   MIT ensemble (Beat This! final0 + final1 + final2), saves compact compressed shard (.npz).
  --mode train   : Loads all shards, trains BeatTCNv6Ultra (supports --resume-ckpt for chained 2-phase
                   10+ hour background training on GitHub Actions CPU, --save-ckpt-only to hand off Phase 1 -> Phase 2).
  --mode all     : Single-process end-to-end (for Colab / Kaggle GPU).

ONNX Contract (100% drop-in compatible with KittyTune OnnxBeatTracker):
  Input : input_spectrogram [1, 1500, 128] float32
  Output: beat [1, 1500] float32, downbeat [1, 1500] float32
"""
import argparse
import copy
import gc
import glob
import hashlib
import inspect
import math
import os
import shutil
import subprocess
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, N_FFT, HOP, N_MELS, FPS, CHUNK, BORDER = 22050, 1024, 441, 128, 50.0, 1500, 6
APP_LEFT_PAD = 6
MEL_U8_MAX = 11.475


# Exact Beat This! & KittyTune mel filterbank (bit-exact with v3 & Kotlin frontend)
def hz_to_mel_slaney(hz):
    f_sp = 200.0 / 3.0
    return hz / f_sp if hz < 1000.0 else 1000.0 / f_sp + math.log(hz / 1000.0) / (math.log(6.4) / 27.0)


def mel_to_hz_slaney(mel):
    f_sp = 200.0 / 3.0
    return mel * f_sp if mel < 1000.0 / f_sp else 1000.0 * math.exp((math.log(6.4) / 27.0) * (mel - 1000.0 / f_sp))


def build_beat_filterbank():
    m0, m1 = hz_to_mel_slaney(30.0), hz_to_mel_slaney(11000.0)
    edges = [mel_to_hz_slaney(m0 + (m1 - m0) * i / (N_MELS + 1)) for i in range(N_MELS + 2)]
    bins = N_FFT // 2 + 1
    fb = np.zeros((N_MELS, bins), dtype=np.float64)
    for m in range(N_MELS):
        l, c, r = edges[m], edges[m + 1], edges[m + 2]
        for b in range(max(0, int(math.floor(l * N_FFT / SR))), min(bins - 1, int(math.ceil(r * N_FFT / SR))) + 1):
            hz = b * SR / N_FFT
            fb[m, b] = max(0.0, min((hz - l) / (c - l) if c > l else 0.0, (r - hz) / (r - c) if r > c else 0.0))
    return fb


BEAT_FB = build_beat_filterbank()
HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)


def app_mel(pcm22050):
    pad = N_FFT // 2
    if len(pcm22050) <= pad + 1:
        return np.zeros((0, N_MELS), np.float32)
    padded = np.concatenate([pcm22050[pad:0:-1], pcm22050, pcm22050[-2:-2 - pad:-1]])
    frames = (len(padded) - N_FFT) // HOP + 1
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    mag = np.abs(np.fft.rfft(padded[idx] * HANN, axis=1)) / math.sqrt(N_FFT)
    return np.log1p(1000.0 * np.maximum(mag @ BEAT_FB.T, 1e-10)).astype(np.float32)


def load_mono22(path):
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        import librosa
        x, sr = librosa.load(path, sr=None, mono=False)
    if x.ndim > 1:
        x = x.mean(axis=1 if x.shape[0] > x.shape[-1] else 0)
    if sr != SR:
        x = soxr.resample(np.asarray(x, np.float32), sr, SR)
    return np.asarray(x, np.float32)


def chunkify(mel):
    if mel.shape[0] >= CHUNK:
        return mel[:CHUNK], CHUNK
    out = np.zeros((CHUNK, N_MELS), np.float32)
    out[: mel.shape[0]] = mel
    return out, mel.shape[0]


def download_file(url, dst):
    subprocess.run(["wget", "-q", "--tries=5", "--timeout=45", "--retry-connrefused", url, "-O", dst], check=True)


def encode_mel_u8(mel_f32):
    return np.clip(np.round(mel_f32 * (255.0 / MEL_U8_MAX)), 0, 255).astype(np.uint8)


def decode_mel_u8(mel_u8):
    return mel_u8.astype(np.float32) * (MEL_U8_MAX / 255.0)


def save_beat_shard(path, items):
    if not items:
        raise RuntimeError("No items to save in BeatTCN shard!")
    mels, beats, downs, valids = [], [], [], []
    for m_u8, b_f16, d_f16, v in items:
        v = int(v)
        mels.append(m_u8[:v])
        beats.append(b_f16[:v])
        downs.append(d_f16[:v])
        valids.append(v)
    np.savez_compressed(
        path,
        mels=np.concatenate(mels, axis=0),
        beats=np.concatenate(beats, axis=0),
        downs=np.concatenate(downs, axis=0),
        valids=np.array(valids, dtype=np.int32),
    )
    print(f"[shard] Saved {len(items)} clips to {path} ({os.path.getsize(path)/1e6:.1f} MB)", flush=True)


def load_beat_shards(shard_paths):
    items = []
    for sp in sorted(shard_paths):
        z = np.load(sp)
        mels, beats, downs, valids = z["mels"], z["beats"], z["downs"], z["valids"]
        pos = 0
        for v in valids:
            v = int(v)
            items.append((mels[pos : pos + v], beats[pos : pos + v], downs[pos : pos + v], v))
            pos += v
        print(f"[shard] Loaded {len(valids)} clips from {os.path.basename(sp)}", flush=True)
    return items


def prepare_fma_clean_shard(work_dir, max_tracks, dataset="medium", shard_idx=0, num_shards=1):
    meta_csv = os.path.join(work_dir, "fma_metadata", "raw_tracks.csv")
    if not os.path.exists(meta_csv):
        meta_zip = os.path.join(work_dir, "fma_meta.zip")
        print("[1/5] Downloading fma_metadata.zip...", flush=True)
        download_file("https://os.unil.cloud.switch.ch/fma/fma_metadata.zip", meta_zip)
        with zipfile.ZipFile(meta_zip, "r") as zf:
            for m in zf.namelist():
                if m.endswith("raw_tracks.csv"):
                    zf.extract(m, work_dir)
                    break
        os.remove(meta_zip)

    tr = pd.read_csv(meta_csv, low_memory=False)
    lic_col = [c for c in tr.columns if "licen" in c.lower()]
    col = "license_url" if "license_url" in tr.columns else lic_col[0]
    lic = tr[col].astype(str).str.lower()
    ok = (
        lic.str.contains("/by/|attribution", regex=True)
        & ~lic.str.contains("nc|noncommercial|nd|noderivatives|sa|sharealike", regex=True)
    ) | lic.str.contains("zero|cc0|public", regex=True)

    clean_df = tr.loc[ok.fillna(False)].copy()
    keep = set(clean_df["track_id"].astype(int))

    gcol = "track_genres" if "track_genres" in clean_df.columns else None
    prio_ids, normal_ids, low_ids = set(), set(), set()
    if gcol is not None:
        gstr = clean_df[gcol].astype(str).str.lower()
        is_rhythmic = gstr.str.contains(
            "electronic|hip-hop|hip hop|rap|pop|rock|funk|soul|r&b|house|techno|dance|punk|metal|disco|dubstep|drum|trap|reggae|club|electro|synth",
            regex=True,
        )
        is_beatless = gstr.str.contains(
            "ambient|drone|noise|field recording|spoken|sound effects|poetry|interview|minimalism|avant-garde",
            regex=True,
        ) & ~is_rhythmic
        prio_ids = set(clean_df.loc[is_rhythmic, "track_id"].astype(int))
        low_ids = set(clean_df.loc[is_beatless, "track_id"].astype(int))
        normal_ids = keep - prio_ids - low_ids
    else:
        normal_ids = keep

    mp3_dir = os.path.join(work_dir, f"fma_clean_mp3_s{shard_idx}")
    os.makedirs(mp3_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    used_dataset = dataset
    if not existing:
        free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
        use_med = (dataset == "medium") and (free_gb >= 26.0)
        if dataset == "medium" and not use_med:
            print(f"[1/5] Only {free_gb:.1f} GB free (<26 GB) — falling back to fma_small.zip", flush=True)
        used_dataset = "medium" if use_med else "small"
        arch_name = f"fma_{used_dataset}.zip"
        arch_path = os.path.join(work_dir, arch_name)
        print(f"[1/5] Shard {shard_idx}/{num_shards}: Downloading {arch_name} (free disk: {free_gb:.1f} GB)...", flush=True)
        try:
            download_file(f"https://os.unil.cloud.switch.ch/fma/{arch_name}", arch_path)
        except Exception as e:
            if use_med:
                print(f"[1/5] fma_medium failed ({e}), falling back to fma_small.zip...", flush=True)
                if os.path.exists(arch_path):
                    os.remove(arch_path)
                used_dataset = "small"
                arch_name = "fma_small.zip"
                arch_path = os.path.join(work_dir, arch_name)
                download_file("https://os.unil.cloud.switch.ch/fma/fma_small.zip", arch_path)
            else:
                raise

        with zipfile.ZipFile(arch_path, "r") as zf:
            members = [m for m in zf.namelist() if m.endswith(".mp3")]
            rng = np.random.default_rng(0)
            b_prio, b_norm, b_low = [], [], []
            for m in sorted(members):
                base = os.path.basename(m)
                try:
                    tid = int(base[:-4])
                except ValueError:
                    continue
                if tid in prio_ids:
                    b_prio.append(m)
                elif tid in normal_ids:
                    b_norm.append(m)
                elif tid in low_ids:
                    b_low.append(m)
            rng.shuffle(b_prio); rng.shuffle(b_norm); rng.shuffle(b_low)
            ordered = (b_prio + b_norm + b_low[: max(50, int(max_tracks * 0.08))])[:max_tracks]
            my_members = [m for idx_m, m in enumerate(ordered) if (idx_m % num_shards) == shard_idx]
            for member in my_members:
                base = os.path.basename(member)
                with zf.open(member) as sf_, open(os.path.join(mp3_dir, base), "wb") as df_:
                    shutil.copyfileobj(sf_, df_)
        os.remove(arch_path)
        print(
            f"[1/5] Shard {shard_idx}/{num_shards}: Extracted {len(my_members)} / {len(ordered)} clean MP3s from {arch_name} "
            f"(rhythmic={len(b_prio)}, normal={len(b_norm)}, low={len(b_low)}; zip deleted)",
            flush=True,
        )
        existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    return existing, used_dataset, mp3_dir


# ---------------- BeatTCN v6 ULTRA Architecture (Temporal U-Net + 4x RoPE Masked Attention) ----------------

class TriSpec2D(nn.Module):
    """3-ch spectral frontend: [raw, active-frame mean-centered, positive temporal flux]."""
    def __init__(self, out_c=128, c1=16, c2=24, c3=32):
        super().__init__()
        self.c1 = nn.Conv2d(3, c1, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n1 = nn.BatchNorm2d(c1)
        self.c2 = nn.Conv2d(c1, c2, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n2 = nn.BatchNorm2d(c2)
        self.c3 = nn.Conv2d(c2, c3, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.flat_c = c3 * 8
        self.proj_c = nn.Conv1d(self.flat_c, out_c, 1, bias=False)
        self.proj_n = nn.BatchNorm1d(out_c)

    def forward(self, x):
        active = (x.abs().sum(dim=-1, keepdim=True) > 1.0).to(x.dtype)
        denom = active.sum(dim=1, keepdim=True).clamp(min=1.0)
        x_mean = (x * active).sum(dim=1, keepdim=True) / denom
        x_rel = (x - x_mean) * active
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        x_flux = F.relu(x - x_prev) * active
        h = torch.stack([x, x_rel, x_flux], dim=1)
        h = F.relu(self.n1(self.c1(h)))
        h = F.relu(self.n2(self.c2(h)))
        h = self.pool(F.relu(self.n3(self.c3(h))))
        h = h.permute(0, 1, 3, 2).reshape(x.shape[0], self.flat_c, -1)
        return F.relu(self.proj_n(self.proj_c(h))), active.squeeze(-1)

    def fuse(self):
        self.c1 = nn.utils.fuse_conv_bn_eval(self.c1, self.n1); self.n1 = nn.Identity()
        self.c2 = nn.utils.fuse_conv_bn_eval(self.c2, self.n2); self.n2 = nn.Identity()
        self.c3 = nn.utils.fuse_conv_bn_eval(self.c3, self.n3); self.n3 = nn.Identity()
        self.proj_c = nn.utils.fuse_conv_bn_eval(self.proj_c, self.proj_n); self.proj_n = nn.Identity()


class GroupedTCNBlock(nn.Module):
    def __init__(self, c, dil, groups=12, drop=0.12):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil, groups=groups, bias=False)
        self.p1 = nn.Conv1d(c, c, 1, bias=False)
        self.n1 = nn.BatchNorm1d(c)
        self.dp = nn.Dropout(drop)
        self.c2 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil, groups=groups, bias=False)
        self.p2 = nn.Conv1d(c, c, 1, bias=False)
        self.n2 = nn.BatchNorm1d(c)

    def forward(self, x):
        h = F.relu(self.n1(self.p1(self.c1(x))))
        h = self.n2(self.p2(self.c2(self.dp(h))))
        return F.relu(x + h)

    def fuse(self):
        self.p1 = nn.utils.fuse_conv_bn_eval(self.p1, self.n1); self.n1 = nn.Identity()
        self.p2 = nn.utils.fuse_conv_bn_eval(self.p2, self.n2); self.n2 = nn.Identity()
        self.dp = nn.Identity()


class RoPEMaskedAttnBlock(nn.Module):
    """Rotary Position Embedding (Beat This! relative-tempo secret sauce) + Masked Global MHSA."""
    def __init__(self, d=192, heads=6, max_len=512, ffn_mult=2, drop=0.12):
        super().__init__()
        self.d = d; self.heads = heads; self.hd = d // heads
        assert self.hd % 2 == 0
        self.scale = float(self.hd ** -0.5)
        self.pos = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.dp = nn.Dropout(drop)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, d * ffn_mult)
        self.ff2 = nn.Linear(d * ffn_mult, d)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=True)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=True)

    def _apply_rope(self, x, L):
        cos = self.rope_cos[:, :, :L, :]
        sin = self.rope_sin[:, :, :L, :]
        half = self.hd // 2
        rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rot * sin

    def forward(self, x, mask_bias):
        x = x + self.pos(x)
        xt = x.transpose(1, 2)
        h = self.ln1(xt)
        B, L, D = h.shape
        qkv = self.qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self._apply_rope(qkv[0], L), self._apply_rope(qkv[1], L), qkv[2]
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + mask_bias, dim=-1)
        out = torch.matmul(self.dp(att), v).transpose(1, 2).reshape(B, L, D)
        xt = xt + self.dp(self.proj(out))
        xt = xt + self.dp(self.ff2(F.relu(self.ff1(self.ln2(xt)))))
        return xt.transpose(1, 2)

    def fuse(self):
        self.dp = nn.Identity()


class BeatTCNv6Ultra(nn.Module):
    """Temporal U-Net (1500->750->375->750->1500) + 4x RoPE Masked Attention + SumHead."""
    def __init__(self, c_hi=128, c_mid=192, c_bot=192, drop=0.12):
        super().__init__()
        self.front = TriSpec2D(out_c=c_hi, c1=16, c2=24, c3=32)
        self.enc_hi = nn.ModuleList([GroupedTCNBlock(c_hi, d, groups=8, drop=drop) for d in (1, 2)])
        self.down1 = nn.Conv1d(c_hi, c_mid, 4, stride=2, padding=1, bias=False)
        self.down1_n = nn.BatchNorm1d(c_mid)
        self.enc_mid = nn.ModuleList([GroupedTCNBlock(c_mid, d, groups=12, drop=drop) for d in (1, 2, 4, 8, 16)])
        self.down2 = nn.Conv1d(c_mid, c_bot, 4, stride=2, padding=1, bias=False)
        self.down2_n = nn.BatchNorm1d(c_bot)
        self.bot_tcn = nn.ModuleList([GroupedTCNBlock(c_bot, d, groups=12, drop=drop) for d in (1, 4, 16)])
        self.attn = nn.ModuleList([RoPEMaskedAttnBlock(c_bot, heads=6, max_len=512, ffn_mult=2, drop=drop) for _ in range(4)])
        self.up2_proj = nn.Conv1d(c_bot, c_mid, 1, bias=False)
        self.up2_n = nn.BatchNorm1d(c_mid)
        self.dec_mid = nn.ModuleList([GroupedTCNBlock(c_mid, d, groups=12, drop=drop) for d in (1, 2)])
        self.up1_proj = nn.Conv1d(c_mid, c_hi, 1, bias=False)
        self.up1_n = nn.BatchNorm1d(c_hi)
        self.dec_hi = nn.ModuleList([GroupedTCNBlock(c_hi, d, groups=8, drop=drop) for d in (1, 2)])
        self.down_feat = nn.Conv1d(c_hi, c_hi, 1, bias=False)
        self.down_feat_n = nn.BatchNorm1d(c_hi)
        self.head_down = nn.Conv1d(c_hi, 1, 1)
        self.head_beat = nn.Conv1d(c_hi, 1, 1)

    def forward(self, x):
        h1, active = self.front(x)
        for b in self.enc_hi:
            h1 = b(h1)
        h2 = F.relu(self.down1_n(self.down1(h1)))
        for b in self.enc_mid:
            h2 = b(h2)
        g = F.relu(self.down2_n(self.down2(h2)))
        act_4 = F.max_pool1d(active.unsqueeze(1), kernel_size=4, stride=4)
        mask_bias = ((1.0 - act_4) * (-1e4)).unsqueeze(1)
        for b in self.bot_tcn:
            g = b(g)
        for a in self.attn:
            g = a(g, mask_bias)
        u2 = F.interpolate(F.relu(self.up2_n(self.up2_proj(g))), scale_factor=2.0, mode="linear", align_corners=False)
        h2 = h2 + u2
        for b in self.dec_mid:
            h2 = b(h2)
        u1 = F.interpolate(F.relu(self.up1_n(self.up1_proj(h2))), scale_factor=2.0, mode="linear", align_corners=False)
        h1 = h1 + u1
        for b in self.dec_hi:
            h1 = b(h1)
        df = F.relu(self.down_feat_n(self.down_feat(h1)))
        d_log = self.head_down(df).squeeze(1)
        b_log = self.head_beat(h1 + df).squeeze(1)
        return torch.stack([b_log, d_log], dim=-1)

    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.front.fuse()
        for b in list(m.enc_hi) + list(m.enc_mid) + list(m.bot_tcn) + list(m.dec_mid) + list(m.dec_hi):
            b.fuse()
        for a in m.attn:
            a.fuse()
        m.down1 = nn.utils.fuse_conv_bn_eval(m.down1, m.down1_n); m.down1_n = nn.Identity()
        m.down2 = nn.utils.fuse_conv_bn_eval(m.down2, m.down2_n); m.down2_n = nn.Identity()
        m.up2_proj = nn.utils.fuse_conv_bn_eval(m.up2_proj, m.up2_n); m.up2_n = nn.Identity()
        m.up1_proj = nn.utils.fuse_conv_bn_eval(m.up1_proj, m.up1_n); m.up1_n = nn.Identity()
        m.down_feat = nn.utils.fuse_conv_bn_eval(m.down_feat, m.down_feat_n); m.down_feat_n = nn.Identity()
        return m


class BeatTCNExport(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        y = self.m(x)
        return y[:, :, 0], y[:, :, 1]


class ModelEMA:
    def __init__(self, model, decay=0.996):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.mul_(d).add_(mp.detach(), alpha=1.0 - d)
        for eb, mb in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(mb)


# ---------------- Exact KittyTune Battle Decoder ----------------

def pick_peaks(logits, thresh=0.0, radius=3, min_dist=12):
    n = len(logits)
    if n < 2 * radius + 1:
        return np.zeros(0, np.float32)
    cand = []
    for i in range(radius, n - radius):
        v = float(logits[i])
        if v <= thresh:
            continue
        win = logits[i - radius : i + radius + 1]
        if v >= float(win.max()):
            if i > 0 and logits[i] == logits[i - 1]:
                continue
            cand.append(i)
    if not cand:
        return np.zeros(0, np.float32)
    order = sorted(cand, key=lambda idx: -float(logits[idx]))
    kept = []
    for idx in order:
        if all(abs(idx - k) >= min_dist for k in kept):
            kept.append(idx)
    kept.sort()
    out = []
    for i in kept:
        y0, y1, y2 = float(logits[i - 1]), float(logits[i]), float(logits[i + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
        delta = max(-0.5, min(0.5, delta))
        out.append((i + delta) / FPS)
    return np.array(out, np.float32)


def refine_tempo_and_phase(peaks, gate_ms=28.0):
    if len(peaks) < 8:
        return None, 999.0, False, 0
    diffs = np.diff(peaks)
    valid_d = diffs[(diffs >= 60.0 / 220.0) & (diffs <= 60.0 / 40.0)]
    if len(valid_d) < 4:
        return None, 999.0, False, 0
    p0 = float(np.median(valid_d))
    best_inl, best_ph = 0, float(peaks[0])
    for anchor in peaks[:: max(1, len(peaks) // 16)]:
        idx = np.round((peaks - anchor) / p0)
        res = np.abs(peaks - (anchor + idx * p0)) * 1000.0
        inl = int((res <= gate_ms).sum())
        if inl > best_inl:
            best_inl, best_ph = inl, float(anchor)
    p_cur, ph_cur = p0, best_ph
    for _ in range(2):
        idx = np.round((peaks - ph_cur) / p_cur)
        res = np.abs(peaks - (ph_cur + idx * p_cur)) * 1000.0
        mask = res <= gate_ms
        if mask.sum() < 6:
            break
        xi, yi = idx[mask], peaks[mask]
        if np.ptp(xi) < 2:
            break
        slope, intercept = np.polyfit(xi, yi, 1)
        if 60.0 / 220.0 <= slope <= 60.0 / 40.0:
            p_cur, ph_cur = float(slope), float(intercept)
    idx = np.round((peaks - ph_cur) / p_cur)
    res_all = np.abs(peaks - (ph_cur + idx * p_cur)) * 1000.0
    n_inl = int((res_all <= gate_ms).sum())
    med_res = float(np.median(res_all))
    bpm = 60.0 / p_cur
    ok = (40.0 <= bpm <= 220.0) and (n_inl >= max(8, int(0.75 * len(peaks)))) and (med_res <= gate_ms)
    return bpm, med_res, ok, n_inl


def peak_prf(pred_logits, tgt_logits, start_f, end_f, tol_s=0.070):
    pp = pick_peaks(pred_logits[start_f:end_f])
    tp = pick_peaks(tgt_logits[start_f:end_f])
    if len(tp) == 0 and len(pp) == 0:
        return 1.0, 1.0, 1.0, 0, 0
    if len(tp) == 0:
        return 0.0, 1.0, 0.0, len(pp), 0
    if len(pp) == 0:
        return 1.0, 0.0, 0.0, 0, len(tp)
    used = np.zeros(len(tp), bool)
    hit = 0
    for p in pp:
        d = np.abs(tp - p)
        j = int(np.argmin(d))
        if d[j] <= tol_s and not used[j]:
            used[j] = True
            hit += 1
    pr = hit / len(pp)
    rc = hit / len(tp)
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    return pr, rc, f1, len(pp), len(tp)


def downbeat_modal_interval(b_peaks, d_peaks):
    if len(b_peaks) < 8 or len(d_peaks) < 3:
        return None
    b_idx = [int(np.argmin(np.abs(b_peaks - dp))) for dp in d_peaks]
    diffs = [b_idx[i + 1] - b_idx[i] for i in range(len(b_idx) - 1) if b_idx[i + 1] > b_idx[i]]
    if not diffs:
        return None
    vals, cnts = np.unique(diffs, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


# ---------------- Augmentations & Loss ----------------

def freq_shift_mel(mel, shift):
    if shift == 0:
        return mel
    out = np.empty_like(mel)
    if shift > 0:
        out[:, shift:] = mel[:, :-shift]
        out[:, :shift] = mel[:, :1]
    else:
        s = -shift
        out[:, :-s] = mel[:, s:]
        out[:, -s:] = mel[:, -1:]
    return out


def time_stretch_mel_and_tgt(mel, tgt, valid, factor):
    new_v = max(250, min(CHUNK, int(round(valid * factor))))
    if new_v == valid:
        return mel, tgt, valid
    src_t = np.linspace(0.0, valid - 1.0, new_v, dtype=np.float32)
    i0 = np.floor(src_t).astype(np.int32)
    i1 = np.minimum(i0 + 1, valid - 1)
    w = (src_t - i0)[:, None]
    m_out = np.zeros_like(mel)
    t_out = np.full_like(tgt, -12.0)
    m_out[:new_v] = (1.0 - w) * mel[i0] + w * mel[i1]
    t_clamped = np.clip(tgt[:valid], -12.0, 12.0)
    t_out[:new_v] = (1.0 - w) * t_clamped[i0] + w * t_clamped[i1]
    return m_out, t_out, new_v


def mel_mastering_aug(mel_active):
    lin = np.expm1(np.clip(mel_active, 0.0, 14.0))
    gamma = float(np.random.uniform(0.64, 1.15))
    gain = float(np.exp(np.random.uniform(math.log(0.24), math.log(4.0))))
    out = np.log1p(gain * np.power(np.maximum(lin, 0.0), gamma)).astype(np.float32)
    if np.random.rand() < 0.50:
        tilt = np.linspace(
            float(np.random.uniform(-0.42, 0.42)),
            float(np.random.uniform(-0.42, 0.42)),
            N_MELS,
            dtype=np.float32,
        )
        out = np.clip(out + tilt[None, :], 0.0, None)
    return out


class InMemDistillSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        mel_u8, beat_h, down_h, valid = self.items[i]
        v = min(int(valid), CHUNK)
        mel = np.zeros((CHUNK, N_MELS), np.float32)
        mel[:v] = decode_mel_u8(mel_u8[:v])
        tgt = np.full((CHUNK, 2), -12.0, np.float32)
        tgt[:v, 0] = beat_h[:v].astype(np.float32)
        tgt[:v, 1] = down_h[:v].astype(np.float32)
        valid = v
        left_pad = 0

        if self.train:
            if np.random.rand() < 0.02:
                mel = np.maximum(0.0, np.random.randn(CHUNK, N_MELS).astype(np.float32) * 0.02)
                tgt = np.full((CHUNK, 2), -12.0, np.float32)
                return torch.from_numpy(mel), torch.from_numpy(tgt), 0, CHUNK

            # 1) Tempo / time-stretch (+/-15%)
            if valid > 600 and np.random.rand() < 0.38:
                fac = float(np.random.uniform(0.85, 1.15))
                mel, tgt, valid = time_stretch_mel_and_tgt(mel, tgt, valid, fac)

            # 2) Exact KittyTune battle windowing (52%): 18-25s crop at [6 : 6+nl] + zero tail
            if valid > 950 and np.random.rand() < 0.52:
                max_nl = min(valid, CHUNK - APP_LEFT_PAD - 20)
                nl = int(np.random.randint(850, max(851, max_nl)))
                st = int(np.random.randint(0, max(1, valid - nl + 1)))
                lp = APP_LEFT_PAD if np.random.rand() < 0.85 else 0
                m2 = np.zeros_like(mel)
                t2 = np.full_like(tgt, -12.0)
                m2[lp : lp + nl] = mel[st : st + nl]
                t2[lp : lp + nl] = tgt[st : st + nl]
                mel, tgt, left_pad, valid = m2, t2, lp, nl
            elif valid > 60 and np.random.rand() < 0.35:
                sh = int(np.random.randint(1, 30))
                m2 = np.zeros_like(mel)
                t2 = np.full_like(tgt, -12.0)
                nl = valid - sh
                m2[:nl] = mel[sh:valid]
                t2[:nl] = tgt[sh:valid]
                mel, tgt, left_pad, valid = m2, t2, 0, nl

            # 3) Pitch/mel-bin shift (+/-2 bins)
            if np.random.rand() < 0.40:
                fsh = int(np.random.choice([-2, -1, 1, 2]))
                mel[left_pad : left_pad + valid] = freq_shift_mel(mel[left_pad : left_pad + valid], fsh)

            # 4) Mastering compression + loudness (+/-12 dB) + EQ tilt
            if np.random.rand() < 0.80:
                mel[left_pad : left_pad + valid] = mel_mastering_aug(mel[left_pad : left_pad + valid])

            # 5) Breakdown dropout gap (0.5-1.8s) -> teaches RoPE attention to carry beat grid through drops!
            if valid > 500 and np.random.rand() < 0.22:
                gw = int(np.random.randint(25, 90))
                g0 = left_pad + int(np.random.randint(80, valid - gw - 80))
                mel[g0 : g0 + gw] *= float(np.random.uniform(0.0, 0.25))

            # 6) High-frequency 16th-note trap/hyperpop hi-hat distractor (prevents #HABIBATI over-firing!)
            if valid > 400 and np.random.rand() < 0.20:
                hat_step = int(np.random.randint(5, 11))
                hat_pos = np.arange(left_pad + int(np.random.randint(0, hat_step)), left_pad + valid, hat_step)
                hat_gain = float(np.random.uniform(0.35, 1.15))
                mel[hat_pos, 86:124] = np.clip(mel[hat_pos, 86:124] + hat_gain, 0.0, 12.0)

            mel[left_pad : left_pad + valid] = np.clip(
                mel[left_pad : left_pad + valid] + np.random.randn(valid, N_MELS).astype(np.float32) * 0.015,
                0.0,
                None,
            )

            # 7) SpecAugment frequency mask (25%)
            if np.random.rand() < 0.25:
                w = int(np.random.randint(4, 14))
                f0 = int(np.random.randint(0, N_MELS - w))
                mel[left_pad : left_pad + valid, f0 : f0 + w] = 0.0

        return torch.from_numpy(mel), torch.from_numpy(tgt), left_pad, valid


def focal_unbiased_distill_loss(pred, tgt, left_pad, valid):
    B, T_len, _ = pred.shape
    m_active = torch.zeros((B, T_len), dtype=torch.bool, device=pred.device)
    m_pad = torch.zeros((B, T_len), dtype=torch.bool, device=pred.device)
    for bi in range(B):
        lp = int(left_pad[bi])
        v = int(valid[bi])
        s = min(T_len - 1, lp + BORDER)
        e = min(T_len, max(s + 1, lp + v - BORDER))
        m_active[bi, s:e] = True
        if lp > 0:
            m_pad[bi, :lp] = True
        if lp + v + BORDER < T_len:
            m_pad[bi, lp + v + BORDER :] = True

    pb, pd = pred[:, :, 0][m_active], pred[:, :, 1][m_active]
    tb, td = tgt[:, :, 0][m_active], tgt[:, :, 1][m_active]

    qb, qd = torch.sigmoid(tb), torch.sigmoid(td)
    sb, sd = torch.sigmoid(pb).detach(), torch.sigmoid(pd).detach()

    wb = (sb - qb).abs() + 0.15
    wd = (sd - qd).abs() + 0.15

    bce_b = (wb * F.binary_cross_entropy_with_logits(pb, qb, reduction="none")).mean()
    bce_d = (wd * F.binary_cross_entropy_with_logits(pd, qd, reduction="none")).mean()

    reg_b = F.smooth_l1_loss(pb, tb.clamp(-11.0, 11.0))
    reg_d = F.smooth_l1_loss(pd, td.clamp(-11.0, 11.0))
    consist = F.relu(pd - pb).pow(2).mean()

    loss = (bce_b + 0.10 * reg_b) + 2.2 * (bce_d + 0.10 * reg_d) + 0.05 * consist

    if m_pad.any():
        pad_b = pred[:, :, 0][m_pad]
        pad_d = pred[:, :, 1][m_pad]
        loss = loss + 0.10 * (
            F.binary_cross_entropy_with_logits(pad_b, torch.zeros_like(pad_b))
            + F.binary_cross_entropy_with_logits(pad_d, torch.zeros_like(pad_d))
        )
    return loss


def synth_groove(bpm, dur=24.0):
    rng = np.random.default_rng(7)
    n = int(SR * dur); t = np.arange(n) / SR; bs = 60.0 / bpm; ph = t % bs; bi = (t / bs).astype(int)
    kick = np.where(bi % 4 == 0, 1.25, 0.75) * np.exp(-ph * 22) * np.sin(2 * np.pi * (48 + 110 * np.exp(-ph * 45)) * ph)
    snare = np.where((bi % 4 == 1) | (bi % 4 == 3), 1.0, 0.0) * np.exp(-ph * 18) * (0.6 * rng.standard_normal(n) + 0.4 * np.sin(2 * np.pi * 190 * ph))
    crash = np.where(bi % 4 == 0, 1.0, 0.0) * np.exp(-(t % (4 * bs)) * 6.0) * rng.standard_normal(n) * 0.25
    roots = np.array([110.0, 87.31, 130.81, 98.0])[(bi // 4) % 4]
    bass = 0.25 * np.sin(2 * np.pi * roots * t) * np.exp(-ph * 4)
    chords = 0.15 * (np.sin(2 * np.pi * roots * 2 * t) + np.sin(2 * np.pi * roots * 2.5 * t) + np.sin(2 * np.pi * roots * 3 * t))
    s = 0.55 * kick + 0.35 * snare + crash + bass + chords
    return (s / (np.abs(s).max() + 1e-6) * 0.9).astype(np.float32)


def run_labeling(args, device, t_global):
    from beat_this.preprocessing import LogMelSpect
    from beat_this.inference import load_model

    x_chk = (np.random.randn(SR * 20) * 0.3).astype(np.float32)
    a_chk, b_chk = app_mel(x_chk), LogMelSpect()(torch.from_numpy(x_chk)).numpy()
    if b_chk.shape[0] == N_MELS and b_chk.shape[1] != N_MELS:
        b_chk = b_chk.T
    mel_diff = float(np.abs(a_chk - b_chk[: len(a_chk)]).max())
    print(f"[check] app_mel vs Beat This! LogMelSpect max diff = {mel_diff:.5f}", flush=True)
    assert mel_diff < 0.05, f"Mel mismatch: max_diff={mel_diff:.5f}"

    files, used_ds, mp3_dir = prepare_fma_clean_shard(
        args.work_dir, args.max_tracks, args.dataset, args.shard_idx, args.num_shards
    )
    if args.teacher == "ensemble3":
        teacher_names = ["final0", "final1", "final2"]
    elif args.teacher == "ensemble2":
        teacher_names = ["final0", "final1"]
    else:
        teacher_names = [args.teacher]
    print(f"[2/5] Shard {args.shard_idx}/{args.num_shards}: Labeling {len(files)} clips (fma_{used_ds}) with {teacher_names}...", flush=True)
    teachers = [load_model(tn).to(device).eval() for tn in teacher_names]

    items, t0, n_skip, n_beatless = [], time.time(), 0, 0
    label_cap_min = args.max_minutes if args.mode == "label" else min(110.0, args.max_minutes * 0.36)
    for idx_f, f in enumerate(files):
        if (time.time() - t_global) / 60.0 > label_cap_min and len(items) >= 150:
            print(f"[2/5] Labeling cap ({label_cap_min:.0f}m) reached at {len(items)} clips.", flush=True)
            break
        try:
            x = load_mono22(f)[: int(32 * SR)]
            if len(x) < int(10 * SR):
                n_skip += 1; continue
            chunk, valid = chunkify(app_mel(x))
            inp_t = torch.from_numpy(chunk)[None].to(device)
            with torch.no_grad():
                b_sum = d_sum = None
                for tm in teachers:
                    o = tm(inp_t)
                    b_cur, d_cur = o["beat"][0], o["downbeat"][0]
                    b_sum = b_cur if b_sum is None else (b_sum + b_cur)
                    d_sum = d_cur if d_sum is None else (d_sum + d_cur)
                b_log = (b_sum / len(teachers)).cpu().numpy().astype(np.float16)
                d_log = (d_sum / len(teachers)).cpu().numpy().astype(np.float16)
            if not (np.isfinite(b_log).all() and np.isfinite(d_log).all()):
                n_skip += 1; continue
            n_bpk = int((b_log[:valid] > 0.0).sum())
            if n_bpk < 10:
                if n_beatless >= max(10, int(len(items) * 0.05)):
                    n_skip += 1; continue
                n_beatless += 1
            items.append((encode_mel_u8(chunk[:valid]), b_log[:valid], d_log[:valid], int(valid)))
            if len(items) % 80 == 0:
                r = (time.time() - t0) / len(items)
                print(f"  shard {args.shard_idx}: labeled {len(items)}/{len(files)} ({r:.2f} s/clip, beatless={n_beatless}, ETA {r*(len(files)-idx_f-1)/60:.1f}m)", flush=True)
        except Exception as e:
            n_skip += 1
            if n_skip <= 5:
                print(f"  [warn] skip {os.path.basename(f)}: {type(e).__name__}: {e}", flush=True)
    del teachers
    if device == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(mp3_dir, ignore_errors=True)
    gc.collect()
    print(f"[2/5] Shard {args.shard_idx} done: {len(items)} clips (skip {n_skip}, beatless {n_beatless}, {(time.time()-t_global)/60:.1f}m)", flush=True)
    return items, used_ds, "+".join(teacher_names)


def eval_ort_session(sess, val_items):
    bf1s, df1s, dps, drs = [], [], [], []
    g_tot = g_30 = g_22 = tot_dp = tot_dt = 0
    for mel_u8, b_h, d_h, valid in val_items:
        v = min(int(valid), CHUNK)
        xx = np.zeros((1, CHUNK, N_MELS), np.float32)
        xx[0, :v] = decode_mel_u8(mel_u8[:v])
        tb = np.full(CHUNK, -12.0, np.float32); tb[:v] = b_h[:v].astype(np.float32)
        td = np.full(CHUNK, -12.0, np.float32); td[:v] = d_h[:v].astype(np.float32)
        bi, di = sess.run(None, {"input_spectrogram": xx})
        bi, di = bi[0], di[0]
        bf1s.append(peak_prf(bi, tb, BORDER, v - BORDER)[2])
        dp, dr, df1, np_d, nt_d = peak_prf(di, td, BORDER, v - BORDER)
        df1s.append(df1); dps.append(dp); drs.append(dr); tot_dp += np_d; tot_dt += nt_d
        tpk = pick_peaks(tb[BORDER : v - BORDER])
        _, _, tok, _ = refine_tempo_and_phase(tpk)
        if tok:
            g_tot += 1
            _, _, ok30, _ = refine_tempo_and_phase(pick_peaks(bi[BORDER : v - BORDER]))
            g_30 += int(ok30)
            m22 = np.zeros_like(xx)
            n22 = min(1100, v)
            m22[0, APP_LEFT_PAD : APP_LEFT_PAD + n22] = xx[0, :n22]
            bi22, _ = sess.run(None, {"input_spectrogram": m22})
            _, _, ok22, _ = refine_tempo_and_phase(pick_peaks(bi22[0, APP_LEFT_PAD + BORDER : APP_LEFT_PAD + n22 - BORDER]))
            g_22 += int(ok22)
    return {
        "bf1": float(np.mean(bf1s)),
        "df1": float(np.mean(df1s)),
        "dp": float(np.mean(dps)),
        "dr": float(np.mean(drs)),
        "db_ratio": tot_dp / max(tot_dt, 1),
        "g_tot": g_tot,
        "g_30": g_30,
        "g_22": g_22,
        "score": 0.35 * float(np.mean(bf1s)) + 0.35 * float(np.mean(df1s)) + 0.15 * (g_30 / max(g_tot, 1)) + 0.15 * (g_22 / max(g_tot, 1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["label", "train", "all"])
    ap.add_argument("--work-dir", default="/tmp/kt_beat_v6")
    ap.add_argument("--out-dir", default="out_beattcn")
    ap.add_argument("--shard-dir", default="shards_beattcn")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--dataset", default="medium", choices=["medium", "small"])
    ap.add_argument("--teacher", default="ensemble3", choices=["ensemble3", "ensemble2", "final0", "small0"])
    ap.add_argument("--max-tracks", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1.3e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--save-ckpt-only", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=310.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== BeatTCN v6 ULTRA | mode={args.mode} | resume={bool(args.resume_ckpt)} | device={device} | cpus={os.cpu_count()} ===", flush=True)

    if args.mode == "label":
        os.makedirs(args.shard_dir, exist_ok=True)
        items, _, _ = run_labeling(args, device, t_global)
        save_beat_shard(os.path.join(args.shard_dir, f"beattcn_shard_{args.shard_idx}.npz"), items)
        return

    if args.mode == "train":
        shard_paths = sorted(glob.glob(os.path.join(args.shard_dir, "**", "*.npz"), recursive=True))
        assert shard_paths, f"No .npz shards found in {args.shard_dir}"
        items = load_beat_shards(shard_paths)
        used_ds, teacher_label = f"{args.dataset} ({len(shard_paths)} shards)", args.teacher
    else:
        items, used_ds, teacher_label = run_labeling(args, device, t_global)

    assert len(items) >= 200

    # Deterministic train/val split identical across Phase 1 and Phase 2!
    perm = np.random.default_rng(0).permutation(len(items))
    n_val = min(220, max(80, int(len(items) * 0.09)))
    val_items = [items[i] for i in perm[:n_val]]
    train_items = [items[i] for i in perm[n_val:]]
    dl_tr = torch.utils.data.DataLoader(InMemDistillSet(train_items, True), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))
    dl_va = torch.utils.data.DataLoader(InMemDistillSet(val_items, False), batch_size=args.batch_size, num_workers=0)

    student = BeatTCNv6Ultra().to(device)
    ema = ModelEMA(student, decay=0.996 if not args.resume_ckpt else 0.997)
    best_pt = os.path.join(args.out_dir, "beattcn_best.pt")
    ckpt_pt = os.path.join(args.out_dir, "beattcn_ckpt.pt")
    best_score, prev_epochs, hist = -1.0, 0, []

    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        ck = torch.load(args.resume_ckpt, map_location=device)
        student.load_state_dict(ck["student"])
        ema.ema.load_state_dict(ck["ema"])
        best_score = float(ck.get("best_score", -1.0))
        prev_epochs = int(ck.get("ep_done", 0))
        hist = list(ck.get("hist", []))
        if "best_state" in ck:
            torch.save(ck["best_state"], best_pt)
        print(f"[resume] Loaded Phase 1 checkpoint: prev_epochs={prev_epochs}, best_score={best_score:.4f}", flush=True)

    print(f"[3/5] Train={len(train_items)} Val={len(val_items)} | BeatTCNv6Ultra params={sum(p.numel() for p in student.parameters())/1e6:.2f}M | lr={args.lr:.1e}", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=5e-4)
    if args.resume_ckpt:
        # Phase 2 fine-tuning: smooth CosineAnnealingLR from args.lr down to 1e-5
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(dl_tr) * args.epochs, eta_min=1e-5)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=len(dl_tr) * args.epochs, pct_start=0.10)

    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    ep_done = prev_epochs
    max_ep_min = 0.0

    for ep in range(args.epochs):
        elapsed = (time.time() - t_global) / 60.0
        est_next = max_ep_min * 1.15 if max_ep_min > 0 else 0.0
        if ep >= 1 and (elapsed + est_next) >= args.max_minutes:
            print(f"[3/5] Safe time stop ({elapsed:.1f}m + est {est_next:.1f}m >= {args.max_minutes:.0f}m) at epoch {ep_done}!", flush=True)
            break
        t_ep = time.time(); student.train(); tr_l = 0.0
        for mel, tgt, lp, valid in dl_tr:
            opt.zero_grad(set_to_none=True)
            mel_d, tgt_d = mel.to(device, non_blocking=use_amp), tgt.to(device, non_blocking=use_amp)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = focal_unbiased_distill_loss(student(mel_d), tgt_d, lp, valid)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss = focal_unbiased_distill_loss(student(mel_d), tgt_d, lp, valid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
            sched.step()
            ema.update(student)
            tr_l += loss.item()

        use_ema = (prev_epochs + ep) >= 5
        eval_net = ema.ema if use_ema else student
        eval_net.eval(); va_l = 0.0
        bf1s, df1s, d_precs, d_recs = [], [], [], []
        grid_ok = grid_tot = 0
        with torch.no_grad():
            for mel, tgt, lp, valid in dl_va:
                mel_d, tgt_d = mel.to(device), tgt.to(device)
                out = eval_net(mel_d)
                va_l += focal_unbiased_distill_loss(out, tgt_d, lp, valid).item()
                onp, tnp = out.cpu().numpy(), tgt.numpy()
                for bi, vi in enumerate(valid):
                    vi = int(vi)
                    _, _, bf1, _, _ = peak_prf(onp[bi, :, 0], tnp[bi, :, 0], BORDER, vi - BORDER)
                    dp, dr, df1, _, _ = peak_prf(onp[bi, :, 1], tnp[bi, :, 1], BORDER, vi - BORDER)
                    bf1s.append(bf1); df1s.append(df1); d_precs.append(dp); d_recs.append(dr)
                    tpk = pick_peaks(tnp[bi, BORDER : vi - BORDER, 0])
                    _, _, tok, _ = refine_tempo_and_phase(tpk)
                    if tok:
                        grid_tot += 1
                        _, _, pok, _ = refine_tempo_and_phase(pick_peaks(onp[bi, BORDER : vi - BORDER, 0]))
                        grid_ok += int(pok)

        bf1, df1 = float(np.mean(bf1s)), float(np.mean(df1s))
        dp_m, dr_m = float(np.mean(d_precs)), float(np.mean(d_recs))
        gr = grid_ok / max(grid_tot, 1)
        score = 0.40 * bf1 + 0.40 * df1 + 0.20 * gr
        ep_done = prev_epochs + ep + 1
        hist.append((ep_done, tr_l / len(dl_tr), va_l / len(dl_va), bf1, df1, gr))
        tag = "EMA" if use_ema else "RAW"
        print(
            f"  ep {ep_done:2d}/{prev_epochs + args.epochs} [{tag}] | tr={tr_l/len(dl_tr):.4f} va={va_l/len(dl_va):.4f} | "
            f"BeatF1={bf1:.3f} DownF1={df1:.3f} (P={dp_m:.2f} R={dr_m:.2f}) GridPass={gr*100:.1f}% ({grid_ok}/{grid_tot}) | "
            f"{time.time()-t_ep:.0f}s tot={(time.time()-t_global)/60:.1f}m",
            flush=True,
        )
        max_ep_min = max(max_ep_min, (time.time() - t_ep) / 60.0)
        if score > best_score:
            best_score = score
            torch.save(eval_net.state_dict(), best_pt)

    # Always save resumable checkpoint
    best_state = torch.load(best_pt, map_location="cpu") if os.path.exists(best_pt) else ema.ema.state_dict()
    torch.save(
        {
            "student": student.state_dict(),
            "ema": ema.ema.state_dict(),
            "best_state": best_state,
            "best_score": best_score,
            "ep_done": ep_done,
            "hist": hist,
        },
        ckpt_pt,
    )
    print(f"[ckpt] Saved checkpoint {ckpt_pt} (ep_done={ep_done}, best_score={best_score:.4f})", flush=True)
    if args.save_ckpt_only:
        return

    if hist:
        arr = np.array(hist)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot(arr[:, 0], arr[:, 1], label="train"); ax[0].plot(arr[:, 0], arr[:, 2], label="val")
        ax[0].set_title("BeatTCN v6 ULTRA Loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(arr[:, 0], arr[:, 3], label="Beat F1"); ax[1].plot(arr[:, 0], arr[:, 4], label="Down F1")
        ax[1].plot(arr[:, 0], arr[:, 5], label="GridPass", ls="--")
        ax[1].set_title("BeatTCN v6 ULTRA Val Metrics"); ax[1].legend(); ax[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "beattcn_train.png"), dpi=120)
        plt.close()

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    print("[4/5] Fusing BN & exporting ONNX (FP32 + Auto-Best QDQ INT8: MinMax vs Entropy)...", flush=True)
    student.load_state_dict(torch.load(best_pt, map_location="cpu"))
    exp_net = BeatTCNExport(student.fuse_for_export()).cpu().eval()
    fp32_path = os.path.join(args.out_dir, "beattcn_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "beattcn_int8.onnx")
    kw = dict(opset_version=17, input_names=["input_spectrogram"], output_names=["beat", "downbeat"])
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(exp_net, torch.randn(1, CHUNK, N_MELS), fp32_path, **kw)

    gm = onnx.load(fp32_path)
    convs = [n.name for n in gm.graph.node if n.op_type == "Conv"]
    assert len(convs) >= 4 and not any(n.op_type == "BatchNormalization" for n in gm.graph.node)

    excl_ops = {
        "Abs", "ReduceSum", "Greater", "Cast", "Div", "Sub", "Neg",
        "Softmax", "LayerNormalization", "ReduceMean", "Pow", "Sqrt", "Resize", "Slice",
    }
    nodes_to_exclude = [n.name for n in gm.graph.node if n.op_type in excl_ops]
    nodes_to_exclude += [convs[0], convs[-1], convs[-2]]
    for n in gm.graph.node:
        if ("front" in n.name and n.op_type in ("Mul", "Concat", "Unsqueeze", "Clip", "Relu")) or ("attn" in n.name and n.op_type in ("Add", "Mul", "Concat")):
            nodes_to_exclude.append(n.name)
    nodes_to_exclude = sorted(set(nodes_to_exclude))

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=110):
            self.samples = []
            for idx_c, item in enumerate(data_items[:limit]):
                v = min(int(item[3]), CHUNK)
                m = np.zeros((CHUNK, N_MELS), np.float32)
                m[:v] = decode_mel_u8(item[0][:v])
                if idx_c % 3 == 1:
                    m2 = np.zeros_like(m)
                    n22 = min(1100, v)
                    m2[APP_LEFT_PAD : APP_LEFT_PAD + n22] = m[:n22]
                    m = m2
                elif idx_c % 3 == 2:
                    lin = np.expm1(np.clip(m, 0.0, 14.0))
                    m = np.log1p(2.5 * np.power(np.maximum(lin, 0.0), 0.78)).astype(np.float32)
                self.samples.append(m[None])
            self.i = 0

        def get_next(self):
            if self.i >= len(self.samples):
                return None
            out = {"input_spectrogram": self.samples[self.i]}
            self.i += 1
            return out

        def rewind(self):
            self.i = 0

    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2; so2.inter_op_num_threads = 1
    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
    s_fp = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    fp_res = eval_ort_session(s_fp, val_items)
    print(f"  [FP32] BeatF1={fp_res['bf1']:.3f} DownF1={fp_res['df1']:.3f} Grid30={fp_res['g_30']}/{fp_res['g_tot']} Grid22={fp_res['g_22']}/{fp_res['g_tot']}", flush=True)

    best_q_method, best_q_res = None, None
    for q_name, q_method, q_lim in [("MinMax", CalibrationMethod.MinMax, 90), ("Entropy", CalibrationMethod.Entropy, 32)]:
        if q_name == "Entropy" and best_q_res is not None and (time.time() - t_global) / 60.0 > 315.0:
            print("  [INT8-Entropy] skipped to protect upload time margin", flush=True)
            continue
        cand_path = os.path.join(args.work_dir, f"beattcn_int8_{q_name}.onnx")
        try:
            quantize_static(
                fp32_path, cand_path, Calib(train_items, limit=q_lim), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method=q_method, nodes_to_exclude=nodes_to_exclude,
            )
            s_cand = ort.InferenceSession(cand_path, so2, providers=["CPUExecutionProvider"])
            res = eval_ort_session(s_cand, val_items)
            print(f"  [INT8-{q_name}] BeatF1={res['bf1']:.3f} DownF1={res['df1']:.3f} Grid30={res['g_30']}/{res['g_tot']} Grid22={res['g_22']}/{res['g_tot']} score={res['score']:.4f}", flush=True)
            if best_q_res is None or res["score"] > best_q_res["score"]:
                best_q_method, best_q_res = q_name, res
                shutil.copy2(cand_path, int8_path)
            del s_cand
            gc.collect()
        except Exception as e:
            print(f"  [INT8-{q_name}] skipped ({e})", flush=True)

    assert best_q_res is not None, "INT8 quantization failed!"
    print(f"[5/5] Selected INT8 method: {best_q_method} | Benchmarking speed & grooves...", flush=True)

    s_i8 = ort.InferenceSession(int8_path, so2, providers=["CPUExecutionProvider"])
    s_i8_1 = ort.InferenceSession(int8_path, so1, providers=["CPUExecutionProvider"])
    assert [o.name for o in s_i8.get_outputs()] == ["beat", "downbeat"]

    x0 = np.zeros((1, CHUNK, N_MELS), np.float32)
    v0 = min(int(val_items[0][3]), CHUNK)
    x0[0, :v0] = decode_mel_u8(val_items[0][0][:v0])
    s_i8.run(None, {"input_spectrogram": x0}); s_i8_1.run(None, {"input_spectrogram": x0})
    t2, t1 = [], []
    for _ in range(25):
        ts = time.perf_counter(); s_i8.run(None, {"input_spectrogram": x0}); t2.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_i8_1.run(None, {"input_spectrogram": x0}); t1.append(time.perf_counter() - ts)
    ms2, ms1 = float(np.median(t2) * 1000), float(np.median(t1) * 1000)

    groove_lines = []
    for bpm in (95.0, 110.0, 115.0, 128.0, 140.0):
        mel_g = app_mel(synth_groove(bpm, 24.0))
        ch = np.zeros((CHUNK, N_MELS), np.float32)
        v = min(len(mel_g), CHUNK - APP_LEFT_PAD)
        ch[APP_LEFT_PAD : APP_LEFT_PAD + v] = mel_g[:v]
        bo, do = s_i8.run(None, {"input_spectrogram": ch[None]})
        bo = bo[0, APP_LEFT_PAD : APP_LEFT_PAD + v]
        do = do[0, APP_LEFT_PAD : APP_LEFT_PAD + v]
        bpk, dpk = pick_peaks(bo), pick_peaks(do)
        pb, res_ms, ok, _ = refine_tempo_and_phase(bpk)
        mod_db = downbeat_modal_interval(bpk, dpk)
        exp_d = int(round(24.0 * bpm / 240.0))
        groove_lines.append(
            f"| {bpm:5.1f} | {pb if pb else 0:5.1f} | {len(bpk):2d} | {len(dpk):2d} (~{exp_d}) | mod={mod_db} | {res_ms:4.1f} ms ({'OK' if ok else 'FAIL'}) |"
        )

    sil_ch, sil_v = chunkify(app_mel(np.zeros(int(SR * 20), np.float32)))
    sb, sd = s_i8.run(None, {"input_spectrogram": sil_ch[None]})
    sil_b, sil_d = len(pick_peaks(sb[0, :sil_v])), len(pick_peaks(sd[0, :sil_v]))

    # Remove heavy ckpt from final artifact dir so uploaded artifact stays slim (~12 MB)
    for tmp_f in (ckpt_pt, best_pt):
        if os.path.exists(tmp_f):
            os.remove(tmp_f)

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    summary_md = (
        f"## BeatTCN v6 ULTRA (`beattcn_int8.onnx`)\n\n"
        f"- **File:** `beattcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`, quant: `{best_q_method}`)\n"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (1500 frames):** **`{ms2:.1f} ms`** (2t) / `{ms1:.1f} ms` (1t)\n"
        f"- **Val FP32 vs Teacher ({teacher_label}):** Beat F1 = `{fp_res['bf1']:.3f}`, Downbeat F1 = `{fp_res['df1']:.3f}`\n"
        f"- **Val INT8 vs Teacher:** Beat F1 = **`{best_q_res['bf1']:.3f}`**, Downbeat F1 = **`{best_q_res['df1']:.3f}`** (P=`{best_q_res['dp']:.3f}`, R=`{best_q_res['dr']:.3f}`, count ratio=`{best_q_res['db_ratio']:.2f}x`)\n"
        f"- **Battle LSQ Grid Pass (28 ms gate):** 30s FP32=`{fp_res['g_30']}/{fp_res['g_tot']}` ({fp_res['g_30']/max(fp_res['g_tot'],1)*100:.1f}%), 30s INT8=`{best_q_res['g_30']}/{best_q_res['g_tot']}` ({best_q_res['g_30']/max(best_q_res['g_tot'],1)*100:.1f}%), 22s+6pad INT8=`{best_q_res['g_22']}/{best_q_res['g_tot']}` ({best_q_res['g_22']/max(best_q_res['g_tot'],1)*100:.1f}%)\n"
        f"- **Silence check (20s):** `{sil_b}` beats, `{sil_d}` downbeats\n"
        f"- **Dataset & Training:** `fma_{used_ds}`, train `{len(train_items)}`, val `{len(val_items)}`, total epochs `{ep_done}`, phase time `{(time.time()-t_global)/60:.1f} min`\n\n"
        f"### Synthetic 4/4 Battle-Window Groove Check (24s + 6-frame left border)\n"
        f"| True BPM | Pred BPM | Beats | Downbeats | dbInt | LSQ Grid |\n|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(groove_lines) + "\n"
    )
    with open(os.path.join(args.out_dir, "beattcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)


if __name__ == "__main__":
    main()
