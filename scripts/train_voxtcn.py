#!/usr/bin/env python3
"""KittyTune VoxTCN v8 TITAN — 3-Stage Wide Harmonic U-Net (T/8 RoPE) + Dark-Trap/Hyperpop Vocal FX + Baked Calib + ORT.

Key v8 TITAN upgrades over v7 APEX (fixing v7 BABYLON-head regression while keeping v7+ speed!):
  1. Full v6+ Capacity (~2.06M params / ~2.3 MB INT8) at v7+ Speed: 3-stage Wide Dense U-Net (T->T/2->T/4->T/8;
     80/128/160/192, mid_ratio=0.75, 44 Convs) + 2x RoPE MHSA at T/8 + 3 strategic FP32 SE gates.
  2. Fixes BABYLON-head dark-trap/cloud-rap regression: removes the poisoned slowed+reverb vocal-formant pad
     hard negative (which taught v7 to reject dark processed vocals) and adds pitch-shifted/dark-trap/chopped
     reverbed vocal FX as POSITIVE vocal mixes + balanced hard negative count (450 total).
  3. Verifies calibrated PyTorch vs FP32 ONNX bit-parity (<1e-3), proving (a, b) head calibration is baked
     directly into head.weight/head.bias before export, plus optional pre-optimized .ort export.
  4. Dynamic-T contract 100% preserved for ANY odd/even T (tested on 251, 500, 503, 777, 1001, 1200, 1500).

ONNX Contract (100% drop-in compatible with KittyTune OnnxVocalTracker / Syvenu):
  Input : mel [1, T, 128] float32 (dynamic T, works for ANY odd/even T up to 4000)
  Output: presence [1, T] float32 (FP32 Sigmoid baked in graph, calibrated for threshold 0.5)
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
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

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
from scipy.ndimage import median_filter
from scipy.signal import fftconvolve, lfilter
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SR, N_FFT, HOP, N_MELS, FPS, CHUNK = 22050, 1024, 441, 128, 50.0, 1500
T_FFT, T_HOP, T_FRAMES = 4096, 1024, 476
SEG_SAMP = 485100  # Exact SCNet static contract [1, 4, 2049, 476]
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


def load44(path):
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        import librosa
        x, sr = librosa.load(path, sr=None, mono=False)
    if x.ndim > 1:
        x = x.mean(axis=1 if x.shape[0] > x.shape[-1] else 0)
    if sr != 44100:
        x = soxr.resample(np.asarray(x, np.float32), sr, 44100)
    return np.asarray(x, np.float32)


def encode_mel_u8(mel_f32):
    return np.clip(np.round(mel_f32 * (255.0 / MEL_U8_MAX)), 0, 255).astype(np.uint8)


def decode_mel_u8(mel_u8):
    return mel_u8.astype(np.float32) * (MEL_U8_MAX / 255.0)


def encode_tgt_u8(tgt_f32):
    out = np.full(len(tgt_f32), 255, dtype=np.uint8)
    m = tgt_f32 >= 0.0
    out[m] = np.clip(np.round(tgt_f32[m] * 250.0), 0, 250).astype(np.uint8)
    return out


def decode_tgt_u8(tgt_u8):
    out = np.full(len(tgt_u8), -1.0, dtype=np.float32)
    m = tgt_u8 <= 250
    out[m] = tgt_u8[m].astype(np.float32) / 250.0
    return out


def save_vox_shard(path, items):
    if not items:
        raise RuntimeError("No items to save in VoxTCN shard!")
    mels, tgts, valids, means, is_synths = [], [], [], [], []
    for m_u8, t_u8, v, mean_sh, is_s in items:
        v = int(v)
        mels.append(m_u8[:v])
        tgts.append(t_u8[:v])
        valids.append(v)
        means.append(float(mean_sh))
        is_synths.append(bool(is_s))
    np.savez_compressed(
        path,
        mels=np.concatenate(mels, axis=0),
        tgts=np.concatenate(tgts, axis=0),
        valids=np.array(valids, dtype=np.int32),
        means=np.array(means, dtype=np.float32),
        is_synths=np.array(is_synths, dtype=np.bool_),
    )
    print(f"[shard] Saved {len(items)} clips to {path} ({os.path.getsize(path)/1e6:.1f} MB)", flush=True)


def load_vox_shards(shard_paths):
    real_items, synth_items = [], []
    for sp in sorted(shard_paths):
        z = np.load(sp)
        mels, tgts, valids, means, is_synths = z["mels"], z["tgts"], z["valids"], z["means"], z["is_synths"]
        pos = 0
        nr = ns = 0
        for v, ms, is_s in zip(valids, means, is_synths):
            v = int(v)
            rec = (mels[pos : pos + v], tgts[pos : pos + v], v, float(ms), bool(is_s))
            if is_s:
                synth_items.append(rec); ns += 1
            else:
                real_items.append(rec); nr += 1
            pos += v
        print(f"[shard] Loaded {nr} real + {ns} synth from {os.path.basename(sp)}", flush=True)
    return real_items, synth_items


def scnet_spec(mono44):
    seg = min(len(mono44), SEG_SAMP)
    x = mono44[:seg].astype(np.float64)
    mean, std = x.mean(), max(x.std(), 1e-5)
    norm = (x - mean) / std
    pad = T_FFT // 2
    padded = np.zeros((T_FRAMES - 1) * T_HOP + T_FFT, np.float64)
    padded[pad : pad + seg] = norm
    for i in range(pad):
        padded[i] = norm[min(pad - i, seg - 1)]
    for i in range(pad + seg, len(padded)):
        d = i - (pad + seg) + 1
        padded[i] = norm[seg - 1 - d] if d <= seg - 1 else 0.0
    idx = np.arange(T_FFT)[None, :] + T_HOP * np.arange(T_FRAMES)[:, None]
    spec = np.fft.rfft(padded[idx], axis=1) / 64.0
    re = np.ascontiguousarray(spec.real.T).astype(np.float32)
    im = np.ascontiguousarray(spec.imag.T).astype(np.float32)
    return np.stack([re, im, re, im])[None], std, seg


def vocal_share(mono44, sess):
    mix, std, seg = scnet_spec(mono44)
    out = sess.run(None, {"mix_spec": mix})[0][0]
    def stem_e(i0, i1):
        s = out[i0] + 1j * out[i1]
        return np.abs(s) ** 2
    voc = stem_e(12, 13)
    oth = stem_e(8, 9) + stem_e(0, 1) + stem_e(4, 5)
    v = np.sqrt(voc[16:420].sum(0)) * std
    i_ = np.sqrt(oth[16:420].sum(0)) * std
    share = np.where(v < std * 0.03, 0.0, np.clip(1.45 * v / (v + i_ + 1e-6), 0, 1))
    steps = max(1, int(seg / 44100 * 10))
    fps_stft = 44100.0 / T_HOP
    raw10 = np.array([
        share[int(f * fps_stft / 10) : max(int(f * fps_stft / 10) + 1, int((f + 1) * fps_stft / 10))].mean()
        for f in range(steps)
    ], np.float32)
    if len(raw10) >= 5:
        raw10 = median_filter(raw10, size=3, mode="nearest").astype(np.float32)
    return raw10


def overlap_add_scnet(x44, take_frames, sess):
    """Runs 3 overlapping 11s SCNet windows across up to 30s audio with smooth triangular overlap-add!
    Produces continuous, edge-artifact-free targets from ~0.4s to ~29.6s (zero middle gap!).
    """
    n_samp = len(x44)
    if n_samp >= SEG_SAMP + int(16 * 44100):
        # 3 overlapping windows covering [0..11], [9.5..20.5], [end-11..end]
        st2 = max(0, n_samp - SEG_SAMP)
        st1 = st2 // 2
        starts = [0, st1, st2]
    elif n_samp >= SEG_SAMP + int(6 * 44100):
        starts = [0, max(0, n_samp - SEG_SAMP)]
    else:
        starts = [0]

    acc = np.zeros(take_frames, np.float64)
    wsum = np.zeros(take_frames, np.float64)
    max_share = 0.0
    trim10 = 4  # Trim 0.4s at very outer ends of each SCNet window

    for wi, st in enumerate(starts):
        seg = x44[st : st + SEG_SAMP]
        share = vocal_share(seg, sess)
        if share.size <= 2 * trim10 + 10:
            continue
        sh_c = share[trim10 : -trim10]
        max_share = max(max_share, float(sh_c.max()))
        st_sec = st / 44100.0 + trim10 / 10.0
        dur_sec = len(sh_c) / 10.0
        st_f = int(round(st_sec * FPS))
        seg_f = min(int(round(dur_sec * FPS)), take_frames - st_f)
        if seg_f <= 20:
            continue
        vals = np.interp(np.arange(seg_f) / FPS, np.arange(len(sh_c)) / 10.0, sh_c)
        # Tapered weight (flat 1.0 in center, smooth linear ramp over first/last 50 frames = 1.0s)
        w = np.ones(seg_f, np.float64)
        ramp = min(50, seg_f // 4)
        if ramp > 1:
            if wi > 0:
                w[:ramp] = np.linspace(0.05, 1.0, ramp)
            if wi < len(starts) - 1:
                w[-ramp:] = np.linspace(1.0, 0.05, ramp)
        acc[st_f : st_f + seg_f] += vals * w
        wsum[st_f : st_f + seg_f] += w

    tgt = np.full(take_frames, -1.0, np.float32)
    valid_m = wsum > 1e-6
    tgt[valid_m] = (acc[valid_m] / wsum[valid_m]).astype(np.float32)
    return tgt, max_share


def exact_stem_ratio_target(voc44, bed44, n_frames_50hz):
    """Exact SCNet-calibrated target 1.45*v/(v+i) on 44.1kHz bins 16..420 from clean stems."""
    mix44 = voc44 + bed44
    std = max(float(mix44.std()), 1e-5)
    n = len(mix44)
    pad = T_FFT // 2
    n_stft = max(1, (n - 1) // T_HOP + 1)
    def band_rms(sig):
        p = np.pad(sig.astype(np.float64) / std, (pad, pad + T_FFT), mode="reflect")
        idx = np.arange(T_FFT)[None, :] + T_HOP * np.arange(n_stft)[:, None]
        sp = np.fft.rfft(p[idx], axis=1) / 64.0
        e = np.abs(sp[:, 16:420]) ** 2
        return np.sqrt(e.sum(axis=1)) * std
    v = band_rms(voc44)
    i_ = band_rms(bed44)
    share = np.where(v < std * 0.03, 0.0, np.clip(1.45 * v / (v + i_ + 1e-6), 0.0, 1.0)).astype(np.float32)
    steps = max(1, int(n / 44100.0 * 10))
    fps_stft = 44100.0 / T_HOP
    sh10 = np.array([
        share[int(f * fps_stft / 10) : max(int(f * fps_stft / 10) + 1, int((f + 1) * fps_stft / 10))].mean()
        for f in range(steps)
    ], np.float32)
    if len(sh10) >= 5:
        sh10 = median_filter(sh10, size=3, mode="nearest").astype(np.float32)
    return np.interp(np.arange(n_frames_50hz) / FPS, np.arange(len(sh10)) / 10.0, sh10).astype(np.float32)


_WORKER_SESS = None


def _init_scnet_worker(scnet_path, threads):
    global _WORKER_SESS
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    _WORKER_SESS = ort.InferenceSession(scnet_path, so, providers=["CPUExecutionProvider"])


def _label_one_clip(path):
    try:
        x44 = load44(path)
        zone = min(len(x44), 30 * 44100)
        if zone < 44100 * 12:
            return None
        x44 = x44[:zone]
        mel_full = app_mel(soxr.resample(x44, 44100, SR))
        take = min(mel_full.shape[0], CHUNK)
        tgt, max_share = overlap_add_scnet(x44, take, _WORKER_SESS)
        if (tgt >= 0).sum() < 200:
            return None
        mean_sh = float(tgt[tgt >= 0].mean())
        return (encode_mel_u8(mel_full[:take]), encode_tgt_u8(tgt), int(take), max_share, mean_sh, path)
    except Exception as e:
        return ("ERR", f"{os.path.basename(path)}: {type(e).__name__}: {e}")


def download_file(url, dst):
    subprocess.run(["wget", "-q", "--tries=5", "--timeout=60", "--retry-connrefused", url, "-O", dst], check=True)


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
        is_modern = gstr.str.contains(
            "pop|hip-hop|hip hop|rap|rock|soul|r&b|electronic|punk|indie|folk|singer|metal|dance|house|synth|funk|vocal",
            regex=True,
        )
        is_drone = gstr.str.contains("field recording|noise|drone|sound effects", regex=True) & ~is_modern
        prio_ids = set(clean_df.loc[is_modern, "track_id"].astype(int))
        low_ids = set(clean_df.loc[is_drone, "track_id"].astype(int))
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
            rng = np.random.default_rng(1)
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
            ordered = (b_prio + b_norm + b_low[: max(30, int(max_tracks * 0.05))])[:max_tracks]
            my_members = [m for idx_m, m in enumerate(ordered) if (idx_m % num_shards) == shard_idx]
            for member in my_members:
                base = os.path.basename(member)
                with zf.open(member) as sf_, open(os.path.join(mp3_dir, base), "wb") as df_:
                    shutil.copyfileobj(sf_, df_)
        os.remove(arch_path)
        print(f"[1/5] Shard {shard_idx}/{num_shards}: Extracted {len(my_members)} / {len(ordered)} clean MP3s from {arch_name} (zip deleted)", flush=True)
        existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    return existing, used_dataset, mp3_dir


import sys


def safe_torch_load(path, map_location="cpu"):
    kw = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kw["weights_only"] = False
    return torch.load(path, **kw)


def safe_tar_extract(tf, member, dst_dir):
    if "filter" in inspect.signature(tf.extract).parameters:
        tf.extract(member, dst_dir, filter="data")
    else:
        tf.extract(member, dst_dir)


# ---------------- Modern Pop / Dark-Trap / Cloud-Rap / Slowed+Reverb Vocal FX & Clean Hard Negatives ----------------

def apply_modern_vocal_fx(y44, rng):
    out = y44.astype(np.float32)
    style = rng.random()
    is_dark_trap = style < 0.22
    is_slowed = (not is_dark_trap) and (style < 0.36)
    if is_dark_trap:
        # Dark-trap / hyperpop pitched & formant-shifted vocal (e.g. Kai Angel / BABYLON head!)
        rate = float(rng.choice([rng.uniform(0.72, 0.86), rng.uniform(1.16, 1.38)]))
        out = soxr.resample(out, 44100, int(round(44100 * rate))).astype(np.float32)
    elif is_slowed:
        rate = float(rng.uniform(0.76, 0.88))
        out = soxr.resample(out, 44100, int(round(44100 * rate))).astype(np.float32)
    elif rng.random() < 0.65:
        rate = float(rng.uniform(0.82, 1.24))
        out = soxr.resample(out, 44100, int(round(44100 * rate))).astype(np.float32)

    if (is_dark_trap or rng.random() < 0.48) and len(out) > 4000:
        d_samp = int(rng.integers(550, 1800))
        detune = float(rng.uniform(0.990, 1.010))
        dbl = soxr.resample(out, 44100, int(round(44100 * detune))).astype(np.float32)
        L = min(len(out) - d_samp, len(dbl))
        if L > 0:
            out[d_samp : d_samp + L] += dbl[:L] * float(rng.uniform(0.35, 0.78))

    if is_dark_trap or rng.random() < 0.65:
        drive = float(rng.uniform(2.5, 7.5)) if is_dark_trap else float(rng.uniform(1.8, 6.0))
        pk = float(np.abs(out).max()) + 1e-6
        out = np.tanh(out / pk * drive) / math.tanh(drive) * pk

    if rng.random() < (0.45 if is_dark_trap else 0.25):
        fc = float(rng.uniform(800.0, 2300.0))
        r = float(rng.uniform(0.70, 0.88))
        w0 = 2.0 * math.pi * fc / 44100.0
        bp = lfilter([1.0 - r], [1.0, -2.0 * r * math.cos(w0), r * r], out).astype(np.float32)
        out = 0.35 * out + 0.65 * (bp / (float(np.abs(bp).max()) + 1e-6) * (float(np.abs(out).max()) + 1e-6))

    if is_dark_trap or is_slowed or rng.random() < 0.75:
        rt60 = float(rng.uniform(1.1, 2.3)) if (is_dark_trap or is_slowed) else float(rng.uniform(0.25, 1.7))
        ir_len = int(44100 * min(rt60, 1.7))
        t_ir = np.arange(ir_len, dtype=np.float32) / 44100.0
        ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-6.9 * t_ir / rt60)
        alpha = float(rng.uniform(0.12, 0.42))
        ir = lfilter([alpha], [1.0, -(1.0 - alpha)], ir).astype(np.float32)
        ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-6)
        wet = float(rng.uniform(0.30, 0.68)) if (is_dark_trap or is_slowed) else float(rng.uniform(0.15, 0.58))
        rev = fftconvolve(out, ir, mode="full")[: len(out)].astype(np.float32)
        out = (1.0 - wet) * out + wet * rev
    return (out / (float(np.abs(out).max()) + 1e-6)).astype(np.float32)


def synth_hard_negative_44(dur_s, rng):
    """5 clean non-vocal instrumental hard negatives (supersaw, distorted guitar, brass/reed, FM arp, rhythmic saw).
    Excludes slowed vocal-formant pads so dark-trap/cloud-rap vocals (BABYLON) are never suppressed!"""
    n = int(44100 * dur_s)
    t = np.arange(n, dtype=np.float32) / 44100.0
    n_notes = int(rng.integers(10, 34))
    base_hz = float(rng.uniform(155.0, 520.0))
    scale_st = np.array([0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17], dtype=np.float32)
    note_hz = base_hz * (2.0 ** (rng.choice(scale_st, size=n_notes) / 12.0))
    edges = np.linspace(0, n, n_notes + 1, dtype=int)
    f_t = np.zeros(n, dtype=np.float32)
    env = np.zeros(n, dtype=np.float32)
    for k in range(n_notes):
        a, b = edges[k], edges[k + 1]
        if rng.random() < 0.20:
            continue
        f_t[a:b] = note_hz[k]
        L = b - a
        att = min(L // 4, int(44100 * rng.uniform(0.005, 0.09)))
        rel = min(L // 3, int(44100 * rng.uniform(0.02, 0.14)))
        e = np.ones(L, dtype=np.float32)
        if att > 1:
            e[:att] = np.linspace(0.0, 1.0, att)
        if rel > 1:
            e[-rel:] = np.linspace(1.0, 0.0, rel)
        env[a:b] = e
    f_t = lfilter([0.002], [1.0, -0.998], np.where(f_t > 0, f_t, base_hz)).astype(np.float32)
    vib = 1.0 + float(rng.uniform(0.004, 0.028)) * np.sin(2.0 * np.pi * float(rng.uniform(4.2, 7.2)) * t)
    phase = 2.0 * np.pi * np.cumsum(f_t * vib) / 44100.0
    kind = int(rng.integers(0, 5))
    if kind == 0:
        sig = sum(((phase * d) % (2.0 * np.pi)) / np.pi - 1.0 for d in (0.991, 0.997, 1.003, 1.009)) * 0.25
    elif kind == 1:
        raw = np.sin(phase) + 0.55 * np.sin(2.0 * phase) + 0.35 * np.sin(3.0 * phase) + 0.2 * np.sin(5.0 * phase)
        sig = np.tanh(raw * float(rng.uniform(4.5, 10.0)))
    elif kind == 2:
        sig = sum((1.0 / (h ** 0.7)) * np.sin(h * phase) for h in range(1, 8))
    elif kind == 3:
        mod = float(rng.uniform(1.8, 4.5)) * np.sin(phase * float(rng.choice([1.0, 2.0, 3.0])))
        sig = np.sin(phase + mod)
    else:
        saw = ((phase % (2.0 * np.pi)) / np.pi - 1.0)
        sig = saw * (0.5 + 0.5 * np.sin(2.0 * np.pi * float(rng.uniform(1.5, 4.0)) * t))
    sig = (sig * env).astype(np.float32)
    fc = float(rng.uniform(550.0, 2800.0))
    r = float(rng.uniform(0.86, 0.96))
    w0 = 2.0 * math.pi * fc / 44100.0
    sig = lfilter([1.0 - r], [1.0, -2.0 * r * math.cos(w0), r * r], sig).astype(np.float32)
    ir_len = int(44100 * 0.75)
    ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-6.9 * np.arange(ir_len) / (44100.0 * 0.75))
    ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-6)
    sig = 0.62 * sig + 0.38 * fftconvolve(sig, ir, mode="full")[:n].astype(np.float32)
    return (sig / (float(np.abs(sig).max()) + 1e-6)).astype(np.float32)


def build_synthetic_mixes_shard(work_dir, clean_beds, shard_idx=0, num_shards=1, use_vocalset=True, use_librispeech=True, use_ruls=True):
    """Builds 1/N shard of 100% clean CC BY/CC0/PD vocal mixes (VocalSet + vocadito + LibriSpeech + RuLS) + hard negatives."""
    synth_items = []
    if not clean_beds:
        return synth_items
    rng = np.random.default_rng(200 + shard_idx)

    bed_pool = []
    for bp in clean_beds[:50]:
        try:
            b = load44(bp)[: 24 * 44100]
            if len(b) >= 14 * 44100:
                bed_pool.append((b / (float(np.abs(b).max()) + 1e-6)).astype(np.float32))
        except Exception:
            pass
    if not bed_pool:
        return synth_items

    def make_mix_item(voc44_raw, bed44, v_gain, b_gain):
        voc_fx = apply_modern_vocal_fx(voc44_raw, rng)
        mix_len = min(len(bed44), max(15 * 44100, min(22 * 44100, len(voc_fx) + 6 * 44100)))
        voc_buf = np.zeros(mix_len, np.float32)
        edge_mode = rng.random()
        if edge_mode < 0.32:
            st = 0
        elif edge_mode < 0.64:
            st = max(0, mix_len - len(voc_fx))
        else:
            st = int(rng.integers(0, max(1, mix_len - min(len(voc_fx), mix_len - 44100))))
        seg = voc_fx[: mix_len - st] * v_gain
        voc_buf[st : st + len(seg)] = seg
        bed_buf = bed44[:mix_len] * b_gain
        mix = voc_buf + bed_buf
        peak = float(np.abs(mix).max()) + 1e-6
        scale = 0.9 / peak
        mix_n, voc_n, bed_n = mix * scale, voc_buf * scale, bed_buf * scale
        if rng.random() < 0.55:
            lim = float(rng.uniform(1.8, 3.8))
            mix_n = (np.tanh(mix_n * lim) / math.tanh(lim)).astype(np.float32)
        mel = app_mel(soxr.resample(mix_n, 44100, SR))
        take = min(len(mel), CHUNK)
        tgt = exact_stem_ratio_target(voc_n, bed_n, take)
        return (encode_mel_u8(mel[:take]), encode_tgt_u8(tgt), int(take), float(tgt.mean()), True)

    def sample_gains():
        if rng.random() < 0.25:
            return float(rng.uniform(0.18, 0.40)), float(rng.uniform(0.62, 0.92))
        return float(rng.uniform(0.26, 0.98)), float(rng.uniform(0.32, 0.88))

    # 1) VocalSet 1.1 (CC BY 4.0)
    n_vs = 0
    target_vs = max(70, int(math.ceil(600.0 / num_shards)))
    if use_vocalset:
        vs_zip = os.path.join(work_dir, f"VocalSet11_s{shard_idx}.zip")
        vs_dir = os.path.join(work_dir, f"vocalset_s{shard_idx}")
        try:
            os.makedirs(vs_dir, exist_ok=True)
            print(f"[2/5] Shard {shard_idx}: Downloading VocalSet 1.1 (CC BY 4.0, 2.1 GB)...", flush=True)
            download_file("https://zenodo.org/records/1442513/files/VocalSet11.zip?download=1", vs_zip)
            with zipfile.ZipFile(vs_zip, "r") as zf:
                wavs = sorted([m for m in zf.namelist() if m.lower().endswith(".wav") and "__MACOSX" not in m])
                my_wavs = [m for idx_m, m in enumerate(wavs) if (idx_m % num_shards) == shard_idx]
                rng.shuffle(my_wavs)
                for m in my_wavs[: target_vs + 60]:
                    base = f"{hashlib.md5(m.encode()).hexdigest()[:10]}_{os.path.basename(m)}"
                    with zf.open(m) as sf_, open(os.path.join(vs_dir, base), "wb") as df_:
                        shutil.copyfileobj(sf_, df_)
            os.remove(vs_zip)
            wav_paths = sorted(glob.glob(os.path.join(vs_dir, "*.wav")))
            rng.shuffle(wav_paths)
            for k, wp in enumerate(wav_paths[:target_vs]):
                try:
                    y, s = sf.read(wp, dtype="float32")
                    if y.ndim > 1:
                        y = y.mean(1)
                    if len(y) < s * 2.0:
                        continue
                    y44 = y if s == 44100 else soxr.resample(np.asarray(y, np.float32), s, 44100)
                    if len(y44) < 8 * 44100 and (k + 1) < len(wav_paths):
                        y2, s2 = sf.read(wav_paths[k + 1], dtype="float32")
                        if y2.ndim > 1:
                            y2 = y2.mean(1)
                        y2_44 = y2 if s2 == 44100 else soxr.resample(np.asarray(y2, np.float32), s2, 44100)
                        y44 = np.concatenate([y44, np.zeros(int(44100 * rng.uniform(0.15, 0.7)), np.float32), y2_44])
                    bed = bed_pool[k % len(bed_pool)]
                    vg, bg = sample_gains()
                    synth_items.append(make_mix_item(y44, bed, vg, bg))
                    n_vs += 1
                except Exception:
                    pass
            shutil.rmtree(vs_dir, ignore_errors=True)
            print(f"[2/5] Shard {shard_idx}: Added {n_vs} SCNet-calibrated VocalSet 1.1 (CC BY 4.0) mixes", flush=True)
        except Exception as e:
            print(f"[2/5] Shard {shard_idx}: VocalSet skipped ({e})", flush=True)
            shutil.rmtree(vs_dir, ignore_errors=True)
            if os.path.exists(vs_zip):
                os.remove(vs_zip)

    # 2) vocadito (CC BY 4.0)
    n_voc = 0
    per_voc = max(1, int(math.ceil(6.0 / num_shards)))
    try:
        import mirdata
        voc_dir = os.path.join(work_dir, f"vocadito_s{shard_idx}")
        os.makedirs(voc_dir, exist_ok=True)
        dset = mirdata.initialize("vocadito", data_home=voc_dir, version="default")
        dset.download()
        for k, tid in enumerate(dset.track_ids):
            y, s = sf.read(dset.track(tid).audio_path, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            y44 = y if s == 44100 else soxr.resample(np.asarray(y, np.float32), s, 44100)
            for j in range(per_voc):
                bed = bed_pool[(k * per_voc + j) % len(bed_pool)]
                vg, bg = sample_gains()
                synth_items.append(make_mix_item(y44, bed, vg, bg))
                n_voc += 1
        shutil.rmtree(voc_dir, ignore_errors=True)
        print(f"[2/5] Shard {shard_idx}: Added {n_voc} SCNet-calibrated vocadito (CC BY 4.0) mixes", flush=True)
    except Exception as e:
        print(f"[2/5] Shard {shard_idx}: vocadito skipped ({e})", flush=True)

    # 3) LibriSpeech dev-clean + test-clean (CC BY 4.0)
    n_libri = 0
    target_libri = max(80, int(math.ceil(540.0 / num_shards)))
    if use_librispeech:
        ls_split = "dev-clean" if (shard_idx % 2 == 0) else "test-clean"
        ls_tar = os.path.join(work_dir, f"{ls_split}_s{shard_idx}.tar.gz")
        ls_dir = os.path.join(work_dir, f"librispeech_s{shard_idx}")
        try:
            os.makedirs(ls_dir, exist_ok=True)
            print(f"[2/5] Shard {shard_idx}: Downloading LibriSpeech {ls_split} (CC BY 4.0)...", flush=True)
            download_file(f"https://www.openslr.org/resources/12/{ls_split}.tar.gz", ls_tar)
            with tarfile.open(ls_tar, "r:gz") as tf:
                flacs = sorted([m for m in tf.getmembers() if m.name.endswith(".flac")], key=lambda m: m.name)
                my_flacs = [m for idx_m, m in enumerate(flacs) if (idx_m % max(1, num_shards // 2)) == (shard_idx // 2)]
                rng.shuffle(my_flacs)
                for m in sorted(my_flacs[: target_libri + 60], key=lambda m: m.offset):
                    safe_tar_extract(tf, m, ls_dir)
            os.remove(ls_tar)
            flac_paths = sorted(glob.glob(os.path.join(ls_dir, "**", "*.flac"), recursive=True))
            rng.shuffle(flac_paths)
            for k, fp in enumerate(flac_paths[:target_libri]):
                y, s = sf.read(fp, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                if len(y) < s * 2.5:
                    continue
                y44 = soxr.resample(np.asarray(y, np.float32), s, 44100)
                if len(y44) < 8 * 44100 and (k + 1) < len(flac_paths):
                    y2, s2 = sf.read(flac_paths[k + 1], dtype="float32")
                    if y2.ndim > 1:
                        y2 = y2.mean(1)
                    y44 = np.concatenate([
                        y44,
                        np.zeros(int(44100 * rng.uniform(0.08, 0.45)), np.float32),
                        soxr.resample(np.asarray(y2, np.float32), s2, 44100),
                    ])
                bed = bed_pool[k % len(bed_pool)]
                vg, bg = sample_gains()
                synth_items.append(make_mix_item(y44, bed, vg, bg))
                n_libri += 1
            shutil.rmtree(ls_dir, ignore_errors=True)
            print(f"[2/5] Shard {shard_idx}: Added {n_libri} SCNet-calibrated LibriSpeech {ls_split} (CC BY 4.0) mixes", flush=True)
        except Exception as e:
            print(f"[2/5] Shard {shard_idx}: LibriSpeech skipped ({e})", flush=True)
            shutil.rmtree(ls_dir, ignore_errors=True)
            if os.path.exists(ls_tar):
                os.remove(ls_tar)

    # 4) Russian LibriSpeech (RuLS — Public Domain)
    n_ru = 0
    target_ru = max(55, int(math.ceil(360.0 / num_shards)))
    if use_ruls:
        ru_tar = os.path.join(work_dir, f"ruls_s{shard_idx}.tar.gz")
        ru_dir = os.path.join(work_dir, f"ruls_s{shard_idx}")
        try:
            free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
            if free_gb >= 15.0:
                os.makedirs(ru_dir, exist_ok=True)
                print(f"[2/5] Shard {shard_idx}: Downloading Russian LibriSpeech RuLS (Public Domain, 9.1 GB, free={free_gb:.1f} GB)...", flush=True)
                download_file("https://www.openslr.org/resources/96/ruls_data.tar.gz", ru_tar)
                with tarfile.open(ru_tar, "r:gz") as tf:
                    wavs = sorted([m for m in tf.getmembers() if m.name.lower().endswith((".wav", ".flac"))], key=lambda m: m.name)
                    my_wavs = [m for idx_m, m in enumerate(wavs) if (idx_m % num_shards) == shard_idx]
                    rng.shuffle(my_wavs)
                    for m in sorted(my_wavs[: target_ru + 50], key=lambda m: m.offset):
                        safe_tar_extract(tf, m, ru_dir)
                os.remove(ru_tar)
                ru_paths = sorted(glob.glob(os.path.join(ru_dir, "**", "*.wav"), recursive=True) + glob.glob(os.path.join(ru_dir, "**", "*.flac"), recursive=True))
                rng.shuffle(ru_paths)
                for k, fp in enumerate(ru_paths[:target_ru]):
                    y, s = sf.read(fp, dtype="float32")
                    if y.ndim > 1:
                        y = y.mean(1)
                    if len(y) < s * 2.5:
                        continue
                    y44 = soxr.resample(np.asarray(y, np.float32), s, 44100)
                    if len(y44) < 8 * 44100 and (k + 1) < len(ru_paths):
                        y2, s2 = sf.read(ru_paths[k + 1], dtype="float32")
                        if y2.ndim > 1:
                            y2 = y2.mean(1)
                        y44 = np.concatenate([
                            y44,
                            np.zeros(int(44100 * rng.uniform(0.08, 0.45)), np.float32),
                            soxr.resample(np.asarray(y2, np.float32), s2, 44100),
                        ])
                    bed = bed_pool[k % len(bed_pool)]
                    vg, bg = sample_gains()
                    synth_items.append(make_mix_item(y44, bed, vg, bg))
                    n_ru += 1
                shutil.rmtree(ru_dir, ignore_errors=True)
                print(f"[2/5] Shard {shard_idx}: Added {n_ru} SCNet-calibrated Russian LibriSpeech (PD) mixes", flush=True)
        except Exception as e:
            print(f"[2/5] Shard {shard_idx}: RuLS skipped ({e})", flush=True)
            shutil.rmtree(ru_dir, ignore_errors=True)
            if os.path.exists(ru_tar):
                os.remove(ru_tar)

    # 5) Clean Hard Negatives (~75/shard = ~450 total — balanced so vocal recall never drops on dark trap!)
    n_neg = max(60, int(math.ceil(450.0 / num_shards)))
    for k in range(n_neg):
        bed = bed_pool[k % len(bed_pool)]
        dur_s = min(20.0, len(bed) / 44100.0)
        L = int(44100 * dur_s)
        lead = synth_hard_negative_44(dur_s, rng)[:L]
        mix = bed[:L] * float(rng.uniform(0.45, 0.85)) + lead * float(rng.uniform(0.25, 0.85))
        mix = mix / (float(np.abs(mix).max()) + 1e-6) * 0.9
        mel = app_mel(soxr.resample(mix, 44100, SR))
        take = min(len(mel), CHUNK)
        tgt_u8 = np.zeros(take, dtype=np.uint8)
        synth_items.append((encode_mel_u8(mel[:take]), tgt_u8, int(take), 0.0, True))
    print(f"[2/5] Shard {shard_idx}: Added {n_neg} clean hard negatives (tgt=0.0)", flush=True)
    del bed_pool
    gc.collect()
    return synth_items


# ---------------- VoxTCN v8 TITAN Architecture (3-Stage Wide Harmonic U-Net + T/8 RoPE + 3 SE) ----------------

class HarmonicQuadSpec2D(nn.Module):
    def __init__(self, out_c=80, c1=16, c2=24, c3=32, edge_pad_t=32):
        super().__init__()
        self.edge_pad_t = edge_pad_t
        self.c1 = nn.Conv2d(4, c1, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n1 = nn.BatchNorm2d(c1)
        c2a = c2 // 2
        c2b = c2 - c2a
        self.c2a = nn.Conv2d(c1, c2a, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n2a = nn.BatchNorm2d(c2a)
        self.c2b = nn.Conv2d(c1, c2b, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3), bias=False)
        self.n2b = nn.BatchNorm2d(c2b)
        self.c3 = nn.Conv2d(c2, c3, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.flat_c = c3 * 8
        self.proj_c = nn.Conv1d(self.flat_c, out_c, 1, bias=False)
        self.proj_n = nn.BatchNorm1d(out_c)

    def forward(self, x):
        active = (x.abs().sum(dim=-1, keepdim=True) > 0.05).to(x.dtype)
        denom = active.sum(dim=1, keepdim=True).clamp(min=1.0)
        x_mean = (x * active).sum(dim=1, keepdim=True) / denom
        x_rel = (x - x_mean) * active
        x_up = torch.cat([x[:, :, 3:], x[:, :, -3:]], dim=-1)
        x_dn = torch.cat([x[:, :, :3], x[:, :, :-3]], dim=-1)
        x_harm = (x - 0.5 * (x_up + x_dn)) * active
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        x_mod = (x - x_prev).abs() * active
        h = torch.stack([x, x_rel, x_harm, x_mod], dim=1)
        if self.edge_pad_t > 0:
            p = self.edge_pad_t
            h = torch.cat([h[:, :, :1, :].repeat(1, 1, p, 1), h, h[:, :, -1:, :].repeat(1, 1, p, 1)], dim=2)
        h = F.relu(self.n1(self.c1(h)))
        h = torch.cat([F.relu(self.n2a(self.c2a(h))), F.relu(self.n2b(self.c2b(h)))], dim=1)
        h = self.pool(F.relu(self.n3(self.c3(h))))
        h = h.permute(0, 1, 3, 2).reshape(x.shape[0], self.flat_c, -1)
        return F.relu(self.proj_n(self.proj_c(h)))

    def fuse(self):
        self.c1 = nn.utils.fuse_conv_bn_eval(self.c1, self.n1); self.n1 = nn.Identity()
        self.c2a = nn.utils.fuse_conv_bn_eval(self.c2a, self.n2a); self.n2a = nn.Identity()
        self.c2b = nn.utils.fuse_conv_bn_eval(self.c2b, self.n2b); self.n2b = nn.Identity()
        self.c3 = nn.utils.fuse_conv_bn_eval(self.c3, self.n3); self.n3 = nn.Identity()
        self.proj_c = nn.utils.fuse_conv_bn_eval(self.proj_c, self.proj_n); self.proj_n = nn.Identity()


class DenseWideTCNBlock(nn.Module):
    def __init__(self, c, dil, mid_ratio=0.75, drop=0.14):
        super().__init__()
        cm = max(32, int(round(c * mid_ratio / 8.0)) * 8)
        self.c1 = nn.Conv1d(c, cm, 3, padding=dil, dilation=dil, bias=False)
        self.n1 = nn.BatchNorm1d(cm)
        self.dp = nn.Dropout(drop)
        self.c2 = nn.Conv1d(cm, c, 3, padding=dil, dilation=dil, bias=False)
        self.n2 = nn.BatchNorm1d(c)

    def forward(self, x):
        h = F.relu(self.n1(self.c1(x)))
        h = self.n2(self.c2(self.dp(h)))
        return F.relu(x + h)

    def fuse(self):
        self.c1 = nn.utils.fuse_conv_bn_eval(self.c1, self.n1); self.n1 = nn.Identity()
        self.c2 = nn.utils.fuse_conv_bn_eval(self.c2, self.n2); self.n2 = nn.Identity()
        self.dp = nn.Identity()


class LightSE1d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc1 = nn.Conv1d(c, c // r, 1)
        self.fc2 = nn.Conv1d(c // r, c, 1)

    def forward(self, x):
        s = x.mean(dim=-1, keepdim=True) + 0.5 * x.amax(dim=-1, keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(s))))


class RoPEAttnBlock(nn.Module):
    def __init__(self, d=192, heads=6, max_len=1024, ffn_mult=2, drop=0.14):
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

    def forward(self, x):
        x = x + self.pos(x)
        xt = x.transpose(1, 2)
        h = self.ln1(xt)
        B, L, D = h.shape
        qkv = self.qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self._apply_rope(qkv[0], L), self._apply_rope(qkv[1], L), qkv[2]
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(self.dp(att), v).transpose(1, 2).reshape(B, L, D)
        xt = xt + self.dp(self.proj(out))
        xt = xt + self.dp(self.ff2(F.relu(self.ff1(self.ln2(xt)))))
        return xt.transpose(1, 2)

    def fuse(self):
        self.dp = nn.Identity()


class VoxTCNv8Titan(nn.Module):
    """Dynamic-T 3-Stage Wide Harmonic U-Net (T -> T/2 -> T/4 -> T/8 -> T) + 2x T/8 RoPE MHSA + 3 Strategic SE.
    ~2.06M params (~2.3 MB INT8), 44 Convs -> restores full v6+ capacity at faster-than-v7 speed!"""
    def __init__(self, c1=80, c2=128, c3=160, c4=192, mid_ratio=0.75, drop=0.14, edge_pad_t=32):
        super().__init__()
        self.edge_pad_t = edge_pad_t
        self.front = HarmonicQuadSpec2D(out_c=c1, c1=16, c2=24, c3=32, edge_pad_t=edge_pad_t)
        self.enc1 = nn.ModuleList([DenseWideTCNBlock(c1, 1, mid_ratio, drop)])
        self.down1 = nn.Conv1d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.down1_n = nn.BatchNorm1d(c2)
        self.enc2 = nn.ModuleList([DenseWideTCNBlock(c2, d, mid_ratio, drop) for d in (1, 2, 4)])
        self.se_mid = LightSE1d(c2)
        self.down2 = nn.Conv1d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.down2_n = nn.BatchNorm1d(c3)
        self.enc3 = nn.ModuleList([DenseWideTCNBlock(c3, d, mid_ratio, drop) for d in (1, 2, 4)])
        self.down3 = nn.Conv1d(c3, c4, 3, stride=2, padding=1, bias=False)
        self.down3_n = nn.BatchNorm1d(c4)
        self.bot_tcn = nn.ModuleList([DenseWideTCNBlock(c4, d, mid_ratio, drop) for d in (1, 4)])
        self.se_bot = LightSE1d(c4)
        self.attn = nn.ModuleList([RoPEAttnBlock(c4, heads=6, max_len=1024, ffn_mult=2, drop=drop) for _ in range(2)])
        self.up3_proj = nn.Conv1d(c4, c3, 1, bias=False)
        self.up3_n = nn.BatchNorm1d(c3)
        self.dec3 = nn.ModuleList([DenseWideTCNBlock(c3, 1, mid_ratio, drop)])
        self.up2_proj = nn.Conv1d(c3, c2, 1, bias=False)
        self.up2_n = nn.BatchNorm1d(c2)
        self.dec2 = nn.ModuleList([DenseWideTCNBlock(c2, 1, mid_ratio, drop)])
        self.se_dec = LightSE1d(c2)
        self.up1_proj = nn.Conv1d(c2, c1, 1, bias=False)
        self.up1_n = nn.BatchNorm1d(c1)
        self.dec1 = nn.ModuleList([DenseWideTCNBlock(c1, 1, mid_ratio, drop)])
        self.head = nn.Conv1d(c1, 1, 1)

    def forward(self, x):
        h1 = self.front(x)
        for b in self.enc1:
            h1 = b(h1)
        h2 = F.relu(self.down1_n(self.down1(h1)))
        for b in self.enc2:
            h2 = b(h2)
        h2 = self.se_mid(h2)
        h3 = F.relu(self.down2_n(self.down2(h2)))
        for b in self.enc3:
            h3 = b(h3)
        g = F.relu(self.down3_n(self.down3(h3)))
        for b in self.bot_tcn:
            g = b(g)
        g = self.se_bot(g)
        for a in self.attn:
            g = a(g)
        u3 = F.interpolate(F.relu(self.up3_n(self.up3_proj(g))), scale_factor=2.0, mode="linear", align_corners=False)
        h3 = h3 + u3[:, :, : h3.shape[-1]]
        for b in self.dec3:
            h3 = b(h3)
        u2 = F.interpolate(F.relu(self.up2_n(self.up2_proj(h3))), scale_factor=2.0, mode="linear", align_corners=False)
        h2 = h2 + u2[:, :, : h2.shape[-1]]
        for b in self.dec2:
            h2 = b(h2)
        h2 = self.se_dec(h2)
        u1 = F.interpolate(F.relu(self.up1_n(self.up1_proj(h2))), scale_factor=2.0, mode="linear", align_corners=False)
        h1 = h1 + u1[:, :, : h1.shape[-1]]
        for b in self.dec1:
            h1 = b(h1)
        out = self.head(h1)
        if self.edge_pad_t > 0:
            p = self.edge_pad_t
            out = out[:, :, p:-p]
        return out.transpose(1, 2)

    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.front.fuse()
        for b in list(m.enc1) + list(m.enc2) + list(m.enc3) + list(m.bot_tcn) + list(m.dec3) + list(m.dec2) + list(m.dec1):
            b.fuse()
        for a in m.attn:
            a.fuse()
        for cname, nname in [
            ("down1", "down1_n"), ("down2", "down2_n"), ("down3", "down3_n"),
            ("up3_proj", "up3_n"), ("up2_proj", "up2_n"), ("up1_proj", "up1_n"),
        ]:
            setattr(m, cname, nn.utils.fuse_conv_bn_eval(getattr(m, cname), getattr(m, nname)))
            setattr(m, nname, nn.Identity())
        return m


class VoxExport(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, mel):
        return torch.sigmoid(self.net(mel).squeeze(-1))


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


# ---------------- Dataset, Time-Splice CutMix, Boundary+Corr Loss & Real-Val Calibration ----------------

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


class InMemVoxSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        mel_u8, tgt_u8, valid, _, _ = self.items[i]
        mel = decode_mel_u8(mel_u8[:valid])
        tgt = decode_tgt_u8(tgt_u8[:valid])
        if self.train:
            if np.random.rand() < 0.02:
                L = int(np.random.randint(500, 1100))
                return (
                    np.maximum(0.0, np.random.randn(L, N_MELS).astype(np.float32) * 0.02),
                    np.zeros(L, np.float32),
                )
            if np.random.rand() < 0.45:
                fsh = int(np.random.choice([-2, -1, 1, 2]))
                mel = freq_shift_mel(mel, fsh)
            if np.random.rand() < 0.80:
                mel = mel_mastering_aug(mel)
            mel = np.clip(mel + np.random.randn(*mel.shape).astype(np.float32) * 0.015, 0.0, None)
            if np.random.rand() < 0.30:
                w = int(np.random.randint(4, 12)); f0 = int(np.random.randint(0, N_MELS - w))
                mel[:, f0 : f0 + w] = 0.0
            if len(mel) > 200 and np.random.rand() < 0.20:
                tw = int(np.random.randint(8, 30)); t0 = int(np.random.randint(0, len(mel) - tw))
                mel[t0 : t0 + tw] = 0.0
                tgt[t0 : t0 + tw] = -1.0
        return mel, tgt


def multi_len_cutmix_collate(batch):
    batch_T = int(np.random.choice([500, 650, 800, 1000, 1150]))
    mels, tgts = [], []
    for mel, tgt in batch:
        L = len(mel)
        sup = np.where(tgt >= 0)[0]
        if L >= batch_T:
            if len(sup) > 0 and np.random.rand() < 0.78:
                mode = np.random.rand()
                if mode < 0.35:
                    s0 = int(sup[0]) + int(np.random.randint(0, min(60, max(1, len(sup) // 3))))
                    st = min(s0, L - batch_T)
                elif mode < 0.70:
                    e0 = int(sup[-1]) + 1 - int(np.random.randint(0, min(60, max(1, len(sup) // 3))))
                    st = max(0, min(e0 - batch_T, L - batch_T))
                else:
                    c = int(sup[np.random.randint(0, len(sup))])
                    st = max(0, min(c - batch_T // 2, L - batch_T))
            else:
                st = int(np.random.randint(0, L - batch_T + 1))
            mels.append(mel[st : st + batch_T].copy())
            tgts.append(tgt[st : st + batch_T].copy())
        else:
            m_out = np.zeros((batch_T, N_MELS), np.float32)
            t_out = np.full(batch_T, -1.0, np.float32)
            m_out[:L] = mel; t_out[:L] = tgt
            mels.append(m_out); tgts.append(t_out)

    B = len(mels)
    if B >= 2:
        for i in range(B):
            if np.random.rand() < 0.28:
                j = (i + int(np.random.randint(1, B))) % B
                seam = int(np.random.randint(batch_T // 4, 3 * batch_T // 4))
                mels[i][seam:] = mels[j][seam:]
                tgts[i][seam:] = tgts[j][seam:]
                tgts[i][max(0, seam - 1) : min(batch_T, seam + 2)] = -1.0

    return torch.from_numpy(np.stack(mels)), torch.from_numpy(np.stack(tgts))


def val_collate(batch):
    max_L = max(len(m) for m, _ in batch)
    mels, tgts = [], []
    for mel, tgt in batch:
        L = len(mel)
        m_out = np.zeros((max_L, N_MELS), np.float32)
        t_out = np.full(max_L, -1.0, np.float32)
        m_out[:L] = mel; t_out[:L] = tgt
        mels.append(m_out); tgts.append(t_out)
    return torch.from_numpy(np.stack(mels)), torch.from_numpy(np.stack(tgts))


def vox_v8_loss(pred, tgt):
    logits = pred.squeeze(-1)
    m = tgt >= 0
    if m.sum() == 0:
        return None
    w = torch.ones_like(tgt)
    if tgt.shape[1] > 1:
        m_pair = m[:, 1:] & m[:, :-1]
        is_edge = m_pair & ((tgt[:, 1:] - tgt[:, :-1]).abs() > 0.08)
        w[:, 1:] = torch.where(is_edge, torch.full_like(w[:, 1:], 1.8), w[:, 1:])
        w[:, :-1] = torch.where(is_edge, torch.full_like(w[:, :-1], 1.8), w[:, :-1])

    bce_raw = F.binary_cross_entropy_with_logits(logits[m], tgt[m], reduction="none")
    bce = (w[m] * bce_raw).sum() / w[m].sum().clamp(min=1.0)

    probs = torch.sigmoid(logits)
    l1 = F.l1_loss(probs[m], tgt[m])

    m_pair = m[:, 1:] & m[:, :-1]
    if m_pair.any():
        dp = probs[:, 1:] - probs[:, :-1]
        dt = tgt[:, 1:] - tgt[:, :-1]
        smooth = F.smooth_l1_loss(dp[m_pair], dt[m_pair])
    else:
        smooth = 0.0

    corr_terms = []
    for bi in range(tgt.shape[0]):
        mb = m[bi]
        if mb.sum() >= 32:
            tb = tgt[bi, mb]
            if tb.std() > 0.05:
                pb = probs[bi, mb]
                pb_c = pb - pb.mean()
                tb_c = tb - tb.mean()
                r = (pb_c * tb_c).sum() / (torch.sqrt((pb_c * pb_c).sum() * (tb_c * tb_c).sum()) + 1e-6)
                corr_terms.append(1.0 - r)
    corr_loss = torch.stack(corr_terms).mean() if corr_terms else 0.0

    return bce + 0.15 * l1 + 0.08 * smooth + 0.10 * corr_loss


@torch.no_grad()
def calibrate_vox_head_on_real_val(model, dl_va, device):
    model.eval()
    all_l, all_t = [], []
    for mel, tgt in dl_va:
        logits = model(mel.to(device)).squeeze(-1).cpu().numpy()
        tnp = tgt.numpy()
        m = tnp >= 0
        if m.any():
            all_l.append(logits[m]); all_t.append(tnp[m])
    L_vec = np.concatenate(all_l).astype(np.float64)
    T_vec = np.concatenate(all_t).astype(np.float64)
    Y_bin = (T_vec >= 0.5)

    p0 = 1.0 / (1.0 + np.exp(-np.clip(L_vec, -30, 30)))
    raw_dec = float(np.mean((p0 >= 0.5) == Y_bin))
    raw_bias = float(p0.mean() - T_vec.mean())
    raw_mae = float(np.mean(np.abs(p0 - T_vec)))

    best_a, best_b, best_obj = 1.0, 0.0, raw_dec - 0.25 * abs(raw_bias) - 0.15 * raw_mae
    for a in np.linspace(0.75, 1.35, 13):
        for b in np.linspace(-0.45, 0.45, 37):
            p = 1.0 / (1.0 + np.exp(-np.clip(a * L_vec + b, -30, 30)))
            dec = float(np.mean((p >= 0.5) == Y_bin))
            bias = float(p.mean() - T_vec.mean())
            mae = float(np.mean(np.abs(p - T_vec)))
            obj = dec - 0.25 * abs(bias) - 0.15 * mae
            if obj > best_obj:
                best_obj, best_a, best_b = obj, float(a), float(b)

    model.head.weight.mul_(best_a)
    model.head.bias.mul_(best_a).add_(best_b)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(best_a * L_vec + best_b, -30, 30)))
    print(
        f"[calib] BAKED real-val logit calibration (a={best_a:.3f}, b={best_b:+.3f}) into head.weight/head.bias: "
        f"DecAgree {raw_dec*100:.2f}% -> {np.mean((p1>=0.5)==Y_bin)*100:.2f}%, "
        f"Bias {raw_bias:+.4f} -> {p1.mean()-T_vec.mean():+.4f}",
        flush=True,
    )
    return best_a, best_b


def eval_vox_ort(sess, val_real):
    ys, ps, ts, phr_ag = [], [], [], []
    ker = np.ones(25, np.float32) / 25.0
    for mel_u8, tgt_u8, valid, _, _ in val_real:
        xx = decode_mel_u8(mel_u8[:valid])[None]
        tv = decode_tgt_u8(tgt_u8[:valid])
        pr = sess.run(None, {"mel": xx})[0][0]
        m = tv >= 0
        if m.any():
            ys.append(tv[m] >= 0.5); ps.append(pr[m]); ts.append(tv[m])
            p_sm = np.convolve(np.pad(pr[m], 12, mode="edge"), ker, mode="valid")
            t_sm = np.convolve(np.pad(tv[m], 12, mode="edge"), ker, mode="valid")
            phr_ag.append(float(np.mean((p_sm >= 0.5) == (t_sm >= 0.5))))
    y_all = np.concatenate(ys); p_all = np.concatenate(ps); t_all = np.concatenate(ts)
    auc = float(roc_auc_score(y_all, p_all)) if len(np.unique(y_all)) > 1 else 0.5
    ap = float(average_precision_score(y_all, p_all)) if len(np.unique(y_all)) > 1 else 0.5
    f1 = float(f1_score(y_all, p_all >= 0.5, zero_division=0))
    dec = float(np.mean((p_all >= 0.5) == y_all))
    corr = float(np.corrcoef(p_all, t_all)[0, 1]) if (np.std(p_all) > 1e-6 and np.std(t_all) > 1e-6) else 0.0
    bias = float(p_all.mean() - t_all.mean())
    phrase = float(np.mean(phr_ag)) if phr_ag else dec
    return {
        "auc": auc, "ap": ap, "f1": f1, "dec": dec, "phrase": phrase, "corr": corr, "bias": bias,
        "score": 0.42 * auc + 0.43 * dec + 0.15 * corr - 0.15 * abs(bias),
    }


def try_export_ort(int8_onnx_path):
    ort_path = os.path.splitext(int8_onnx_path)[0] + ".ort"
    try:
        cmd = [
            sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort",
            "--optimization_style", "Fixed",
            int8_onnx_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode == 0 and os.path.exists(ort_path):
            for cfg_f in glob.glob(os.path.splitext(int8_onnx_path)[0] + "*.config"):
                try:
                    os.remove(cfg_f)
                except OSError:
                    pass
            print(f"[ort] Exported pre-optimized ORT model: {ort_path} ({os.path.getsize(ort_path)/1e6:.2f} MB)", flush=True)
            return ort_path
        print(f"[ort] ORT conversion skipped (rc={res.returncode}): {res.stderr.strip()[:200]}", flush=True)
    except Exception as e:
        print(f"[ort] ORT conversion skipped ({e})", flush=True)
    return None


def run_labeling(args, n_cpus, t_global):
    files, used_ds, mp3_dir = prepare_fma_clean_shard(
        args.work_dir, args.max_tracks, args.dataset, args.shard_idx, args.num_shards
    )
    scnet_path = os.path.join(args.work_dir, "scnet.int8.onnx")
    if not os.path.exists(scnet_path):
        print("[2/5] Downloading SCNet teacher (MIT)...", flush=True)
        download_file("https://huggingface.co/sneoww98/KittyTune-AutoMix/resolve/main/scnet.int8.onnx", scnet_path)

    import onnxruntime as _ort_chk
    _so_chk = _ort_chk.SessionOptions(); _so_chk.intra_op_num_threads = min(2, n_cpus); _so_chk.inter_op_num_threads = 1
    _sess_chk = _ort_chk.InferenceSession(scnet_path, _so_chk, providers=["CPUExecutionProvider"])
    _sh_chk = vocal_share(np.random.randn(SEG_SAMP).astype(np.float32) * 0.1, _sess_chk)
    assert _sh_chk.size >= 50 and np.isfinite(_sh_chk).all(), f"SCNet self-test failed: shape={_sh_chk.shape}"
    print(f"[check] SCNet self-test OK: input={_sess_chk.get_inputs()[0].shape}, share_len={len(_sh_chk)}", flush=True)
    del _sess_chk

    n_workers = min(4, max(1, n_cpus // 2)) if n_cpus >= 4 else 1
    threads_per_worker = max(1, n_cpus // n_workers)
    print(f"[2/5] Shard {args.shard_idx}/{args.num_shards}: Labeling {len(files)} clips (fma_{used_ds}, 3x overlap-add SCNet) ({n_workers}x{threads_per_worker}t)...", flush=True)

    real_items, clean_beds = [], []
    t0 = time.time()
    label_cap_min = args.max_minutes if args.mode == "label" else min(130.0, args.max_minutes * 0.43)
    done_cnt = n_err = 0
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_scnet_worker, initargs=(scnet_path, threads_per_worker)
    ) as ex:
        futs = [ex.submit(_label_one_clip, f) for f in files]
        for fut in as_completed(futs):
            done_cnt += 1
            res = fut.result()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "ERR":
                n_err += 1
                if n_err <= 5:
                    print(f"  [warn] shard {args.shard_idx} worker error #{n_err}: {res[1]}", flush=True)
                continue
            if res is not None:
                mel_u8, tgt_u8, take, max_sh, mean_sh, fpath = res
                real_items.append((mel_u8, tgt_u8, take, mean_sh, False))
                if len(clean_beds) < 55 and max_sh < 0.14:
                    clean_beds.append(fpath)
                if len(real_items) % 80 == 0:
                    r = (time.time() - t0) / len(real_items)
                    rem = max(0, len(files) - done_cnt)
                    print(f"  shard {args.shard_idx}: labeled {len(real_items)}/{len(files)} ({r:.2f} s/clip eff, beds={len(clean_beds)}, ETA {r*rem/60:.1f}m)", flush=True)
            if (time.time() - t_global) / 60.0 > label_cap_min and len(real_items) >= 150:
                print(f"[2/5] Shard {args.shard_idx}: Labeling cap ({label_cap_min:.0f}m) reached at {len(real_items)} clips.", flush=True)
                for rem_f in futs:
                    rem_f.cancel()
                break

    print(f"[2/5] Shard {args.shard_idx}: SCNet done ({len(real_items)} clips, {len(clean_beds)} beds, {(time.time()-t_global)/60:.1f}m)", flush=True)
    synth_items = build_synthetic_mixes_shard(
        args.work_dir, clean_beds, args.shard_idx, args.num_shards,
        use_vocalset=not args.no_vocalset,
        use_librispeech=not args.no_librispeech,
        use_ruls=not args.no_ruls,
    )
    shutil.rmtree(mp3_dir, ignore_errors=True)
    gc.collect()
    return real_items, synth_items, used_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["label", "train", "all"])
    ap.add_argument("--work-dir", default="/tmp/kt_vox_v8")
    ap.add_argument("--out-dir", default="out_voxtcn")
    ap.add_argument("--shard-dir", default="shards_voxtcn")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--dataset", default="medium", choices=["medium", "small"])
    ap.add_argument("--max-tracks", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.3e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--save-ckpt-only", action="store_true")
    ap.add_argument("--no-vocalset", action="store_true")
    ap.add_argument("--no-librispeech", action="store_true")
    ap.add_argument("--no-ruls", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=310.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_cpus = max(1, os.cpu_count() or 4)
    if device == "cpu":
        torch.set_num_threads(n_cpus)
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== VoxTCN v8 TITAN | mode={args.mode} | resume={bool(args.resume_ckpt)} | device={device} | cpus={n_cpus} ===", flush=True)

    if args.mode == "label":
        os.makedirs(args.shard_dir, exist_ok=True)
        real_items, synth_items, _ = run_labeling(args, n_cpus, t_global)
        save_vox_shard(os.path.join(args.shard_dir, f"voxtcn_shard_{args.shard_idx}.npz"), real_items + synth_items)
        return

    if args.mode == "train":
        shard_paths = sorted(glob.glob(os.path.join(args.shard_dir, "**", "*.npz"), recursive=True))
        assert shard_paths, f"No .npz shards found in {args.shard_dir}"
        real_items, synth_items = load_vox_shards(shard_paths)
        used_ds = f"{args.dataset} ({len(shard_paths)} shards)"
    else:
        real_items, synth_items, used_ds = run_labeling(args, n_cpus, t_global)

    assert len(real_items) >= 200

    r_perm = np.random.default_rng(0).permutation(len(real_items))
    n_val_r = min(220, max(80, int(len(real_items) * 0.09)))
    val_real = [real_items[i] for i in r_perm[:n_val_r]]
    test_real = [real_items[i] for i in r_perm[n_val_r : 2 * n_val_r]]  # never used for selection/calibration
    train_items = [real_items[i] for i in r_perm[2 * n_val_r:]] + synth_items

    buckets = [0 if it[3] >= 0.25 else (1 if it[3] >= 0.05 else 2) for it in train_items]
    b_cnt = [max(1, buckets.count(b)) for b in (0, 1, 2)]
    b_tgt = [0.52, 0.30, 0.18]
    sample_w = [b_tgt[b] / b_cnt[b] for b in buckets]
    sampler = torch.utils.data.WeightedRandomSampler(sample_w, num_samples=len(train_items), replacement=True)

    dl_tr = torch.utils.data.DataLoader(
        InMemVoxSet(train_items, True), batch_size=args.batch_size, sampler=sampler,
        collate_fn=multi_len_cutmix_collate, num_workers=0, pin_memory=(device == "cuda"),
    )
    dl_va = torch.utils.data.DataLoader(
        InMemVoxSet(val_real, False), batch_size=args.batch_size, shuffle=False,
        collate_fn=val_collate, num_workers=0,
    )

    student = VoxTCNv8Titan().to(device)
    ema = ModelEMA(student, decay=0.996 if not args.resume_ckpt else 0.997)
    best_pt = os.path.join(args.out_dir, "voxtcn_best.pt")
    ckpt_pt = os.path.join(args.out_dir, "voxtcn_ckpt.pt")
    best_score, best_va, prev_epochs, hist = -1.0, 1e9, 0, []

    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        ck = safe_torch_load(args.resume_ckpt, map_location=device)
        student.load_state_dict(ck["student"])
        ema.ema.load_state_dict(ck["ema"])
        best_score = float(ck.get("best_score", -1.0))
        best_va = float(ck.get("best_va", 1e9))
        prev_epochs = int(ck.get("ep_done", 0))
        hist = list(ck.get("hist", []))
        if "best_state" in ck:
            torch.save(ck["best_state"], best_pt)
        print(f"[resume] Loaded Phase 1 checkpoint: prev_epochs={prev_epochs}, best_score={best_score:.4f}", flush=True)

    print(
        f"[3/5] Train={len(train_items)} (real={len(real_items)-2*n_val_r}, test={len(test_real)}, synth={len(synth_items)} | vocal={b_cnt[0]}, mix={b_cnt[1]}, inst/neg={b_cnt[2]}) "
        f"Val_real={len(val_real)} | VoxTCNv8Titan params={sum(p.numel() for p in student.parameters())/1e6:.2f}M | lr={args.lr:.1e}",
        flush=True,
    )

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=4e-4)
    if args.resume_ckpt:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(dl_tr) * args.epochs), eta_min=1e-5)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, len(dl_tr) * args.epochs), pct_start=0.10)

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
        t_ep = time.time(); student.train(); tr_l, nb_tr = 0.0, 0
        for mel, tgt in dl_tr:
            opt.zero_grad(set_to_none=True)
            mel_d, tgt_d = mel.to(device, non_blocking=use_amp), tgt.to(device, non_blocking=use_amp)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = vox_v8_loss(student(mel_d), tgt_d)
                if loss is None:
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss = vox_v8_loss(student(mel_d), tgt_d)
                if loss is None:
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
            sched.step()
            ema.update(student)
            tr_l += loss.item(); nb_tr += 1

        use_ema = (prev_epochs + ep) >= 5
        eval_net = ema.ema if use_ema else student
        eval_net.eval(); va_l, nb_va = 0.0, 0
        ys_ep, ps_ep, ts_ep = [], [], []
        with torch.no_grad():
            for mel, tgt in dl_va:
                logits = eval_net(mel.to(device))
                loss = vox_v8_loss(logits, tgt.to(device))
                if loss is not None:
                    va_l += loss.item(); nb_va += 1
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                tnp = tgt.numpy()
                m = tnp >= 0
                if m.any():
                    ys_ep.append(tnp[m] >= 0.5); ps_ep.append(probs[m]); ts_ep.append(tnp[m])
        va_l /= max(nb_va, 1)
        y_all = np.concatenate(ys_ep); p_all = np.concatenate(ps_ep); t_all = np.concatenate(ts_ep)
        ep_auc = float(roc_auc_score(y_all, p_all)) if len(np.unique(y_all)) > 1 else 0.5
        ep_dec = float(np.mean((p_all >= 0.5) == y_all))
        ep_corr = float(np.corrcoef(p_all, t_all)[0, 1]) if (np.std(p_all) > 1e-6 and np.std(t_all) > 1e-6) else 0.0
        ep_bias = float(p_all.mean() - t_all.mean())
        ep_score = 0.42 * ep_auc + 0.43 * ep_dec + 0.15 * ep_corr - 0.15 * abs(ep_bias)
        ep_done = prev_epochs + ep + 1
        hist.append((ep_done, tr_l / max(nb_tr, 1), va_l, ep_auc, ep_dec))
        tag = "EMA" if use_ema else "RAW"
        print(
            f"  ep {ep_done:2d}/{prev_epochs + args.epochs} [{tag}] | tr={tr_l/max(nb_tr,1):.4f} va={va_l:.4f} | "
            f"AUC={ep_auc:.3f} DecAgree={ep_dec*100:.1f}% Corr={ep_corr:.3f} Bias={ep_bias:+.3f} | {time.time()-t_ep:.0f}s tot={(time.time()-t_global)/60:.1f}m",
            flush=True,
        )
        max_ep_min = max(max_ep_min, (time.time() - t_ep) / 60.0)
        if ep_score > best_score:
            best_score = ep_score; best_va = va_l
            torch.save(eval_net.state_dict(), best_pt)

    best_state = safe_torch_load(best_pt, map_location="cpu") if os.path.exists(best_pt) else copy.deepcopy(ema.ema.state_dict())
    torch.save(
        {
            "student": student.state_dict(),
            "ema": ema.ema.state_dict(),
            "best_state": best_state,
            "best_score": best_score,
            "best_va": best_va,
            "ep_done": ep_done,
            "hist": hist,
        },
        ckpt_pt,
    )
    print(f"[ckpt] Saved checkpoint {ckpt_pt} (ep_done={ep_done}, best_score={best_score:.4f})", flush=True)
    if args.save_ckpt_only:
        return

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    print("[4/5] Baking head calibration on real val, fusing BN & exporting ONNX (FP32 + Auto-Best INT8 + ORT)...", flush=True)
    student.load_state_dict(best_state)
    student.to(device)
    cal_a, cal_b = calibrate_vox_head_on_real_val(student, dl_va, device)

    exp_net = VoxExport(student.fuse_for_export()).cpu().eval()
    fp32_path = os.path.join(args.out_dir, "voxtcn_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "voxtcn_int8.onnx")
    kw = dict(
        opset_version=17, input_names=["mel"], output_names=["presence"],
        dynamic_axes={"mel": {1: "T"}, "presence": {1: "T"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    dummy_v = torch.randn(1, 1200, N_MELS)
    torch.onnx.export(exp_net, dummy_v, fp32_path, **kw)

    gm = onnx.load(fp32_path)
    onnx.checker.check_model(gm)
    convs = [n.name for n in gm.graph.node if n.op_type == "Conv"]
    assert len(convs) >= 4 and not any(n.op_type == "BatchNormalization" for n in gm.graph.node)

    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2; so2.inter_op_num_threads = 1
    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
    s_fp = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_v = exp_net(dummy_v).numpy()
    ox_v = s_fp.run(None, {"mel": dummy_v.numpy()})[0]
    export_err = float(np.abs(pt_v - ox_v).max())
    print(f"[check] PyTorch calibrated vs FP32 ONNX max diff = {export_err:.2e} (a,b baked in head.weight/head.bias)", flush=True)
    assert export_err < 1e-3, f"VoxTCN ONNX export parity failed: {export_err}"

    # Topology-safe FP32 protection: trace stem, final head Conv, and all 6 SE 1x1 Convs feeding Sigmoid gates!
    prod_map = {out_t: n for n in gm.graph.node for out_t in n.output}
    protected_vox_convs = {convs[0], convs[-1]}
    # Final Conv feeding graph output ('presence')
    for out_vi in gm.graph.output:
        q = [out_vi.name]; vis = set()
        while q:
            tn = q.pop(0)
            if tn in vis or tn not in prod_map: continue
            vis.add(tn); nd = prod_map[tn]
            if nd.op_type == "Conv":
                protected_vox_convs.add(nd.name); continue
            q.extend(nd.input)
    # All SE 1x1 Conv pairs feeding internal Sigmoid gates (se_mid, se_bot, se_dec)
    for n in gm.graph.node:
        if n.op_type == "Sigmoid" and n.output[0] not in {o.name for o in gm.graph.output}:
            q = list(n.input); vis = set(); found_c = 0
            while q and found_c < 2:
                tn = q.pop(0)
                if tn in vis or tn not in prod_map: continue
                vis.add(tn); nd = prod_map[tn]
                if nd.op_type == "Conv":
                    protected_vox_convs.add(nd.name); found_c += 1
                if nd.op_type not in ("ReduceMean", "ReduceMax"):
                    q.extend(nd.input)
    assert len(protected_vox_convs) >= 2, f"Expected protected stem+head convs, got {protected_vox_convs}"
    print(f"[check] VoxTCN Protected FP32 Convs ({len(protected_vox_convs)}/{len(convs)}): {sorted(protected_vox_convs)}", flush=True)

    excl_ops = {
        "Abs", "ReduceSum", "Greater", "Cast", "Div", "Sub", "Neg",
        "ReduceMean", "ReduceMax", "Sigmoid", "Squeeze", "Gather", "Tile", "Slice",
        "Softmax", "LayerNormalization", "Pow", "Sqrt", "Resize",
    }
    nodes_to_exclude = [n.name for n in gm.graph.node if n.op_type in excl_ops]
    nodes_to_exclude += sorted(protected_vox_convs)
    for n in gm.graph.node:
        if any(k in n.name for k in ("front/c1", "/head/", "/se_mid/", "/se_bot/", "/se_dec/", "se_mid", "se_bot", "se_dec")):
            nodes_to_exclude.append(n.name)
        if ("front" in n.name and n.op_type in ("Mul", "Concat", "Unsqueeze", "Clip", "Relu")) or ("attn" in n.name and n.op_type in ("Add", "Mul", "Concat")):
            nodes_to_exclude.append(n.name)
    nodes_to_exclude = sorted(set(nodes_to_exclude))

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=110):
            self.samples = []
            for idx_c, it in enumerate(data_items[:limit]):
                m = decode_mel_u8(it[0][: it[2]])
                if idx_c % 3 == 1 and len(m) > 1000:
                    m = m[:1000]
                elif idx_c % 3 == 2:
                    lin = np.expm1(np.clip(m, 0.0, 14.0))
                    m = np.log1p(2.5 * np.power(np.maximum(lin, 0.0), 0.78)).astype(np.float32)
                self.samples.append(m[None])
            self.i = 0

        def get_next(self):
            if self.i >= len(self.samples):
                return None
            out = {"mel": self.samples[self.i]}
            self.i += 1
            return out

        def rewind(self):
            self.i = 0

    fp_res = eval_vox_ort(s_fp, val_real)
    print(f"  [FP32] AUC={fp_res['auc']:.3f} Dec={fp_res['dec']*100:.1f}% Phrase500ms={fp_res['phrase']*100:.1f}% Corr={fp_res['corr']:.3f} Bias={fp_res['bias']:+.3f}", flush=True)

    best_q_method, best_q_res = None, None
    for q_name, q_method, q_lim in [("MinMax", CalibrationMethod.MinMax, 96), ("Entropy", CalibrationMethod.Entropy, 36)]:
        if q_name == "Entropy" and best_q_res is not None and (time.time() - t_global) / 60.0 > 315.0:
            print("  [INT8-Entropy] skipped to protect upload time margin", flush=True)
            continue
        cand_path = os.path.join(args.work_dir, f"voxtcn_int8_{q_name}.onnx")
        try:
            quantize_static(
                fp32_path, cand_path, Calib(train_items, limit=q_lim), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method=q_method, nodes_to_exclude=nodes_to_exclude,
            )
            onnx.checker.check_model(onnx.load(cand_path))
            s_cand = ort.InferenceSession(cand_path, so2, providers=["CPUExecutionProvider"])
            res = eval_vox_ort(s_cand, val_real)
            print(f"  [INT8-{q_name}] AUC={res['auc']:.3f} Dec={res['dec']*100:.1f}% Phrase={res['phrase']*100:.1f}% Corr={res['corr']:.3f} Bias={res['bias']:+.3f} score={res['score']:.4f}", flush=True)
            if best_q_res is None or res["score"] > best_q_res["score"]:
                best_q_method, best_q_res = q_name, res
                shutil.copy2(cand_path, int8_path)
            del s_cand
            gc.collect()
        except Exception as e:
            print(f"  [INT8-{q_name}] skipped ({e})", flush=True)

    assert best_q_res is not None, "INT8 quantization failed!"
    t_res = eval_vox_ort(ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"]), test_real)
    print(f"[TEST] INT8 vs SCNet on unseen tracks: AUC={t_res['auc']:.3f} Dec={t_res['dec']*100:.1f}% Corr={t_res['corr']:.3f}", flush=True)
    ort_path = try_export_ort(int8_path)
    print(f"[5/5] Selected INT8 method: {best_q_method} | Evaluating dynamic-T (odd & even), parity & speed...", flush=True)

    s_i8 = ort.InferenceSession(int8_path, so2, providers=["CPUExecutionProvider"])
    s_i8_1 = ort.InferenceSession(int8_path, so1, providers=["CPUExecutionProvider"])
    assert [o.name for o in s_i8.get_outputs()] == ["presence"]
    for T_chk in (251, 500, 503, 777, 1001, 1200, 1500):
        assert s_i8.run(None, {"mel": np.zeros((1, T_chk, N_MELS), np.float32)})[0].shape == (1, T_chk)

    x0 = decode_mel_u8(val_real[0][0][: min(1200, val_real[0][2])])[None]
    s_i8.run(None, {"mel": x0}); s_i8_1.run(None, {"mel": x0})
    t2, t1, tfp = [], [], []
    for _ in range(30):
        ts = time.perf_counter(); s_i8.run(None, {"mel": x0}); t2.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_i8_1.run(None, {"mel": x0}); t1.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_fp.run(None, {"mel": x0}); tfp.append(time.perf_counter() - ts)
    ms2, ms1, ms_fp = float(np.median(t2) * 1000), float(np.median(t1) * 1000), float(np.median(tfp) * 1000)

    mae_fi, max_fi, dec_fi = [], [], []
    for mel_u8, _, valid, _, _ in val_real:
        xx = decode_mel_u8(mel_u8[:valid])[None]
        pf = s_fp.run(None, {"mel": xx})[0][0]
        pi = s_i8.run(None, {"mel": xx})[0][0]
        diff = np.abs(pf - pi)
        mae_fi.append(float(diff.mean())); max_fi.append(float(diff.max()))
        dec_fi.append(float(np.mean((pf >= 0.5) == (pi >= 0.5))))

    sil_p = s_i8.run(None, {"mel": app_mel(np.zeros(int(SR * 20), np.float32))[None]})[0][0]

    best_vis = max(val_real[:40], key=lambda it: float((decode_tgt_u8(it[1][: it[2]]) >= 0.5).mean()))
    mel_u8, tgt_u8, v, _, _ = best_vis
    tgt_vis = decode_tgt_u8(tgt_u8[:v])
    p_plot = s_i8.run(None, {"mel": decode_mel_u8(mel_u8[:v])[None]})[0][0][:v]
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(v) / FPS, np.where(tgt_vis >= 0, tgt_vis, np.nan), label="SCNet 3x OLA (teacher)", alpha=0.65)
    plt.plot(np.arange(v) / FPS, p_plot, label="VoxTCN v8 TITAN INT8", alpha=0.9)
    plt.xlabel("seconds"); plt.ylim(-0.05, 1.05); plt.legend(); plt.title("VoxTCN v8 TITAN Vocal Activity (real val clip)")
    plt.savefig(os.path.join(args.out_dir, "voxtcn_curve.png"), dpi=120, bbox_inches="tight"); plt.close()

    if hist:
        arr = np.array(hist)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot(arr[:, 0], arr[:, 1], label="train"); ax[0].plot(arr[:, 0], arr[:, 2], label="val")
        ax[0].set_title("VoxTCN v8 TITAN Loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(arr[:, 0], arr[:, 3], label="ROC-AUC"); ax[1].plot(arr[:, 0], arr[:, 4], label="DecAgree")
        ax[1].set_title("VoxTCN v8 TITAN Val Metrics"); ax[1].legend(); ax[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "voxtcn_train.png"), dpi=120)
        plt.close()

    for tmp_f in (ckpt_pt, best_pt):
        if os.path.exists(tmp_f):
            os.remove(tmp_f)

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    ort_line = f"- **ORT Pre-Optimized:** `voxtcn_int8.ort` (`{os.path.getsize(ort_path):,}` bytes)\n" if ort_path else ""

    summary_md = (
        f"## VoxTCN v8 TITAN (`voxtcn_int8.onnx`)\n\n"
        f"- **File:** `voxtcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`, quant: `{best_q_method}`)\n"
        f"{ort_line}"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (~{x0.shape[1]/FPS:.0f}s):** INT8 **`{ms2:.1f} ms`** (2t) / `{ms1:.1f} ms` (1t) | FP32 `{ms_fp:.1f} ms` (2t)\n"
        f"- **Real Val vs SCNet (3x OLA):** ROC-AUC FP32=`{fp_res['auc']:.3f}`, INT8=**`{best_q_res['auc']:.3f}`** | PR-AUC=`{best_q_res['ap']:.3f}` | F1@0.5=`{best_q_res['f1']:.3f}` | Frame DecAgree=**`{best_q_res['dec']*100:.1f}%`** | Phrase500ms=**`{best_q_res['phrase']*100:.1f}%`** | Corr=`{best_q_res['corr']:.3f}` | Bias=`{best_q_res['bias']:+.3f}` (calib a={cal_a:.3f}, b={cal_b:+.3f} **baked into `head.weight`/`head.bias`**)\n"
        f"- **FP32 vs INT8 parity:** `{np.mean(dec_fi)*100:.2f}%` agree, MAE=`{np.mean(mae_fi):.4f}`, max=`{max(max_fi):.4f}`\n"
        f"- **Silence check (20s):** max=`{float(sil_p.max()):.4f}`, mean=`{float(sil_p.mean()):.4f}`\n"
        f"- **Dataset & Training:** `fma_{used_ds}` (3x OLA), train `{len(train_items)}` (synth `{len(synth_items)}`), val `{len(val_real)}`, val loss `{best_va:.4f}`, total epochs `{ep_done}`, phase time `{(time.time()-t_global)/60:.1f} min`\n"
    )
    with open(os.path.join(args.out_dir, "voxtcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)


if __name__ == "__main__":
    main()
