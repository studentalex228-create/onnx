#!/usr/bin/env python3
"""KittyTune BeatTCN v3 (2D Spectral Frontend + Depthwise-Separable TCN + Unbiased Multi-Term KD).
Fixes v2 downbeat over-firing (unbiased BCE + T=2 KD + clamped SmoothL1, channel weight 2.0x),
adds 2D time-frequency frontend for chord/bar/kick separation, and uses FMA-medium (~2200 clean clips).
Drop-in MIT replacement for Nirovi: input_spectrogram [1,1500,128] -> beat [1,1500], downbeat [1,1500].
"""
import argparse, copy, glob, hashlib, inspect, math, os, shutil, subprocess, time, zipfile
import numpy as np, onnx, onnxruntime as ort, pandas as pd, soundfile as sf, soxr, torch
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

SR, N_FFT, HOP, N_MELS, FPS, CHUNK, BORDER = 22050, 1024, 441, 128, 50.0, 1500, 6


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
    out[:mel.shape[0]] = mel
    return out, mel.shape[0]


def download_file(url, dst):
    subprocess.run(["wget", "-q", "--tries=5", "--timeout=45", "--retry-connrefused", url, "-O", dst], check=True)


def prepare_fma_clean(work_dir, max_tracks, dataset="medium"):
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
    ok = (lic.str.contains("/by/|attribution", regex=True)
          & ~lic.str.contains("nc|noncommercial|nd|noderivatives|sa|sharealike", regex=True)
         ) | lic.str.contains("zero|cc0|public", regex=True)
    keep = set(tr.loc[ok.fillna(False), "track_id"].astype(int))
    print(f"[1/5] Clean CC BY / CC0 / Public Domain in metadata: {len(keep)} / {len(tr)}", flush=True)

    mp3_dir = os.path.join(work_dir, "fma_clean_mp3")
    os.makedirs(mp3_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    used_dataset = dataset
    if not existing:
        free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
        use_med = (dataset == "medium") and (free_gb >= 27.0)
        if dataset == "medium" and not use_med:
            print(f"[1/5] Only {free_gb:.1f} GB free (<27 GB) — falling back to fma_small.zip", flush=True)
        used_dataset = "medium" if use_med else "small"
        arch_name = f"fma_{used_dataset}.zip"
        arch_path = os.path.join(work_dir, arch_name)
        print(f"[1/5] Downloading {arch_name} (free disk: {free_gb:.1f} GB)...", flush=True)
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
        extracted = 0
        with zipfile.ZipFile(arch_path, "r") as zf:
            members = [m for m in zf.namelist() if m.endswith(".mp3")]
            # Deterministic shuffle so max_tracks spans diverse genres/folders instead of just 000..040
            rng = np.random.default_rng(0)
            for idx_m in rng.permutation(len(members)):
                member = members[idx_m]
                base = os.path.basename(member)
                try:
                    tid = int(base[:-4])
                except ValueError:
                    continue
                if tid in keep:
                    with zf.open(member) as sf_, open(os.path.join(mp3_dir, base), "wb") as df_:
                        shutil.copyfileobj(sf_, df_)
                    extracted += 1
                    if extracted >= max_tracks:
                        break
        os.remove(arch_path)
        print(f"[1/5] Extracted {extracted} clean MP3s from {arch_name} (zip deleted)", flush=True)
        existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    return existing[:max_tracks], used_dataset


class FastSpec2D(torch.nn.Module):
    """Compact 2D time-frequency frontend: [B, T, 128] -> [B, out_c, T]."""
    def __init__(self, out_c=256, c1=16, c2=24, c3=32):
        super().__init__()
        self.c1 = torch.nn.Conv2d(1, c1, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n1 = torch.nn.BatchNorm2d(c1)
        self.c2 = torch.nn.Conv2d(c1, c2, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n2 = torch.nn.BatchNorm2d(c2)
        self.c3 = torch.nn.Conv2d(c2, c3, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n3 = torch.nn.BatchNorm2d(c3)
        self.pool = torch.nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # 16 -> 8
        self.flat_c = c3 * 8
        self.proj_c = torch.nn.Conv1d(self.flat_c, out_c, 1, bias=False)
        self.proj_n = torch.nn.BatchNorm1d(out_c)

    def forward(self, x):
        h = x.unsqueeze(1)
        h = torch.relu(self.n1(self.c1(h)))
        h = torch.relu(self.n2(self.c2(h)))
        h = self.pool(torch.relu(self.n3(self.c3(h))))
        h = h.permute(0, 1, 3, 2).reshape(x.shape[0], self.flat_c, -1)
        return torch.relu(self.proj_n(self.proj_c(h)))

    def fuse(self):
        self.c1 = torch.nn.utils.fuse_conv_bn_eval(self.c1, self.n1); self.n1 = torch.nn.Identity()
        self.c2 = torch.nn.utils.fuse_conv_bn_eval(self.c2, self.n2); self.n2 = torch.nn.Identity()
        self.c3 = torch.nn.utils.fuse_conv_bn_eval(self.c3, self.n3); self.n3 = torch.nn.Identity()
        self.proj_c = torch.nn.utils.fuse_conv_bn_eval(self.proj_c, self.proj_n); self.proj_n = torch.nn.Identity()


class DSBlock(torch.nn.Module):
    def __init__(self, c, dil, drop=0.12):
        super().__init__()
        self.dw1 = torch.nn.Conv1d(c, c, 3, padding=dil, dilation=dil, groups=c, bias=False)
        self.pw1 = torch.nn.Conv1d(c, c, 1, bias=False)
        self.n1 = torch.nn.BatchNorm1d(c)
        self.dp = torch.nn.Dropout(drop)
        self.dw2 = torch.nn.Conv1d(c, c, 3, padding=dil, dilation=dil, groups=c, bias=False)
        self.pw2 = torch.nn.Conv1d(c, c, 1, bias=False)
        self.n2 = torch.nn.BatchNorm1d(c)

    def forward(self, x):
        h = torch.relu(self.n1(self.pw1(self.dw1(x))))
        h = self.n2(self.pw2(self.dw2(self.dp(h))))
        return torch.relu(x + h)

    def fuse(self):
        self.pw1 = torch.nn.utils.fuse_conv_bn_eval(self.pw1, self.n1); self.n1 = torch.nn.Identity()
        self.pw2 = torch.nn.utils.fuse_conv_bn_eval(self.pw2, self.n2); self.n2 = torch.nn.Identity()
        self.dp = torch.nn.Identity()


class BeatTCNv3(torch.nn.Module):
    def __init__(self, width=256, drop=0.12):
        super().__init__()
        self.front = FastSpec2D(out_c=width, c1=16, c2=24, c3=32)
        self.local = torch.nn.ModuleList([DSBlock(width, d, drop) for d in (1, 2, 4, 8, 16, 32, 64, 128)])
        self.glob = torch.nn.ModuleList([DSBlock(width, d, drop) for d in (32, 64, 128, 256, 512)])
        self.head = torch.nn.Conv1d(width, 2, 1)

    def forward(self, x):
        h = self.front(x)
        for b in self.local:
            h = b(h)
        for b in self.glob:
            h = b(h)
        return self.head(h).transpose(1, 2)

    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.front.fuse()
        for b in list(m.local) + list(m.glob):
            b.fuse()
        return m


class BeatTCNExport(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        y = self.m(x); return y[:, :, 0], y[:, :, 1]


def pick_peaks(logits, thresh=0.0):
    n = len(logits)
    peaks = [i for i in range(n) if logits[i] > thresh and logits[i] >= logits[max(0, i - 3):min(n, i + 4)].max()]
    dedup, idx = [], 0
    while idx < len(peaks):
        mean, c = peaks[idx], 1
        while idx + 1 < len(peaks) and peaks[idx + 1] - mean <= 1.0:
            idx += 1; c += 1; mean += (peaks[idx] - mean) / c
        dedup.append(int(round(mean))); idx += 1
    sp = []
    for f in dedup:
        if not sp or f - sp[-1] >= 12:
            sp.append(f)
        elif logits[f] > logits[sp[-1]]:
            sp[-1] = f
    out = []
    for f in sp:
        if f <= 0 or f + 1 >= n:
            out.append(float(f)); continue
        l, c, r2 = logits[f - 1], logits[f], logits[f + 1]
        den = l - 2 * c + r2
        out.append(f if abs(den) <= 1e-9 else f + max(-0.5, min(0.5, 0.5 * (l - r2) / den)))
    return out


def peak_prf(pred_logits, tgt_logits, valid, tol_s=0.070):
    hi = max(valid - BORDER, BORDER + 1)
    p = np.asarray(pick_peaks(pred_logits[BORDER:hi]), np.float64) / FPS
    t = np.asarray(pick_peaks(tgt_logits[BORDER:hi]), np.float64) / FPS
    if len(p) == 0 and len(t) == 0:
        return 1.0, 1.0, 1.0, 0, 0
    if len(p) == 0 or len(t) == 0:
        return 0.0, 0.0, 0.0, len(p), len(t)
    used = np.zeros(len(t), dtype=bool); tp = 0
    for pi in p:
        d = np.abs(t - pi); d[used] = 1e9; j = int(np.argmin(d))
        if d[j] <= tol_s:
            used[j] = True; tp += 1
    prec = tp / len(p)
    rec = tp / len(t)
    f1 = 2.0 * tp / (len(p) + len(t))
    return prec, rec, f1, len(p), len(t)


def bpm_of(logits):
    pk = pick_peaks(logits)
    if len(pk) < 8:
        return None, len(pk)
    return round(60.0 / float(np.median(np.diff(pk)) / FPS), 1), len(pk)


def grid_residual_ms(pk, true_bpm):
    if len(pk) < 4 or true_bpm <= 0:
        return float("nan")
    per = 60.0 / true_bpm
    times = np.asarray(pk, np.float64) / FPS
    ang = 2.0 * np.pi * (times % per) / per
    ph0 = (math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2.0 * np.pi) * per) % per
    errs = np.abs(((times - ph0 + per / 2.0) % per) - per / 2.0) * 1000.0
    return float(np.median(errs))


def peaks_agree(pa, pb, tol_s=0.028):
    pa, pb = np.asarray(pa, np.float64) / FPS, np.asarray(pb, np.float64) / FPS
    if len(pa) == 0 or len(pb) == 0:
        return 0.0
    return float(np.mean([np.min(np.abs(pb - p)) <= tol_s for p in pa]))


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


class InMemDistillSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        mel_h, beat_h, down_h, valid = self.items[i]
        mel = mel_h.astype(np.float32).copy()
        tgt = np.stack([beat_h, down_h], axis=-1).astype(np.float32)
        if self.train:
            # 1) Random time crop + zero tail (simulates 20-24s windows in KittyTune)
            if valid > 950 and np.random.rand() < 0.40:
                nl = int(np.random.randint(850, valid))
                st = int(np.random.randint(0, valid - nl + 1))
                m2 = np.zeros_like(mel); t2 = np.full_like(tgt, -12.0)
                m2[:nl] = mel[st:st + nl]; t2[:nl] = tgt[st:st + nl]
                mel, tgt, valid = m2, t2, nl
            # 2) Random phase/time shift (0..24 frames)
            elif valid > 60 and np.random.rand() < 0.40:
                sh = int(np.random.randint(1, 25))
                m2 = np.zeros_like(mel); t2 = np.full_like(tgt, -12.0)
                nl = valid - sh
                m2[:nl] = mel[sh:valid]; t2[:nl] = tgt[sh:valid]
                mel, tgt, valid = m2, t2, nl
            # 3) Pitch/mel-bin shift (±2 bins) — big boost for harmonic downbeat generalization
            if np.random.rand() < 0.45:
                fsh = int(np.random.choice([-2, -1, 1, 2]))
                mel[:valid] = freq_shift_mel(mel[:valid], fsh)
            # 4) Gain/bias jitter + subtle Gaussian noise
            mel[:valid] = np.clip(
                mel[:valid] * float(np.random.uniform(0.90, 1.10)) + float(np.random.uniform(-0.15, 0.15)),
                0.0, None,
            )
            mel[:valid] += np.random.randn(valid, N_MELS).astype(np.float32) * 0.015
            # 5) SpecAugment frequency mask
            if np.random.rand() < 0.30:
                w = int(np.random.randint(4, 12)); f0 = int(np.random.randint(0, N_MELS - w))
                mel[:valid, f0:f0 + w] = 0.0
        return torch.from_numpy(mel), torch.from_numpy(tgt), valid


def unbiased_distill_loss(pred, tgt, valid):
    """Strictly unbiased multi-term distillation loss.
    Every term has unique minimum at pred == tgt (ZERO threshold bias shift!).
    Downbeat channel gets 2.0x channel weight so shared backbone prioritizes meter/bars cleanly.
    """
    m = torch.zeros_like(pred[:, :, 0])
    for bi, v in enumerate(valid):
        m[bi, BORDER:max(int(v) - BORDER, BORDER + 1)] = 1.0
    m = m.bool()
    pb, pd = pred[:, :, 0][m], pred[:, :, 1][m]
    tb, td = tgt[:, :, 0][m], tgt[:, :, 1][m]

    # 1) Exact calibrated soft-BCE (T=1)
    bce_b = F.binary_cross_entropy_with_logits(pb, torch.sigmoid(tb))
    bce_d = F.binary_cross_entropy_with_logits(pd, torch.sigmoid(td))
    # 2) Temperature-softened KD (T=2) for dark knowledge (beat 1 vs beat 3 contrast)
    T = 2.0
    kd_b = (T * T) * F.binary_cross_entropy_with_logits(pb / T, torch.sigmoid(tb / T))
    kd_d = (T * T) * F.binary_cross_entropy_with_logits(pd / T, torch.sigmoid(td / T))
    # 3) Clamped logit SmoothL1 (sharp peak shape for parabolic sub-frame interpolation)
    reg_b = F.smooth_l1_loss(pb, tb.clamp(-10.0, 10.0))
    reg_d = F.smooth_l1_loss(pd, td.clamp(-10.0, 10.0))

    loss_b = bce_b + 0.5 * kd_b + 0.08 * reg_b
    loss_d = bce_d + 0.5 * kd_d + 0.08 * reg_d
    return loss_b + 2.0 * loss_d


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/kt_beat")
    ap.add_argument("--out-dir", default="out_beattcn")
    ap.add_argument("--dataset", default="medium", choices=["medium", "small"])
    ap.add_argument("--teacher", default="final0", choices=["final0", "small0"])
    ap.add_argument("--max-tracks", type=int, default=2200)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-minutes", type=float, default=305.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== BeatTCN v3 | device={device} | cpus={os.cpu_count()} | free={shutil.disk_usage(args.work_dir).free/1e9:.1f} GB ===", flush=True)

    from beat_this.preprocessing import LogMelSpect
    from beat_this.inference import load_model
    x_chk = (np.random.randn(SR * 20) * 0.3).astype(np.float32)
    a_chk, b_chk = app_mel(x_chk), LogMelSpect()(torch.from_numpy(x_chk)).numpy()
    if b_chk.shape[0] == N_MELS and b_chk.shape[1] != N_MELS:
        b_chk = b_chk.T
    assert float(np.abs(a_chk - b_chk[:len(a_chk)]).max()) < 0.05, "Mel mismatch"

    files, used_ds = prepare_fma_clean(args.work_dir, args.max_tracks, args.dataset)
    print(f"[2/5] Labeling {len(files)} clips (fma_{used_ds}) with Beat This! {args.teacher}...", flush=True)
    teacher = load_model(args.teacher).to(device).eval()
    items, t0, n_skip = [], time.time(), 0
    label_cap_min = min(115.0, args.max_minutes * 0.38)
    for idx_f, f in enumerate(files):
        if (time.time() - t_global) / 60.0 > label_cap_min and len(items) >= 600:
            print(f"[2/5] Labeling cap ({label_cap_min:.0f}m) reached at {len(items)} clips.", flush=True)
            break
        try:
            x = load_mono22(f)[:int(32 * SR)]
            if len(x) < int(10 * SR):
                n_skip += 1; continue
            chunk, valid = chunkify(app_mel(x))
            with torch.no_grad():
                o = teacher(torch.from_numpy(chunk)[None].to(device))
            b_log = o["beat"][0].cpu().numpy().astype(np.float16)
            d_log = o["downbeat"][0].cpu().numpy().astype(np.float16)
            if not (np.isfinite(b_log).all() and np.isfinite(d_log).all()):
                n_skip += 1; continue
            items.append((chunk.astype(np.float16), b_log, d_log, int(valid)))
            if len(items) % 150 == 0:
                r = (time.time() - t0) / len(items)
                print(f"  labeled {len(items)}/{len(files)} ({r:.2f} s/clip, ETA {r*(len(files)-idx_f-1)/60:.1f}m)", flush=True)
        except Exception:
            n_skip += 1
    del teacher
    shutil.rmtree(os.path.join(args.work_dir, "fma_clean_mp3"), ignore_errors=True)
    print(f"[2/5] Teacher done: {len(items)} clips in RAM (skip {n_skip}, {(time.time()-t_global)/60:.1f}m elapsed)", flush=True)
    assert len(items) >= 200

    perm = np.random.default_rng(0).permutation(len(items))
    n_val = min(180, max(80, int(len(items) * 0.10)))
    val_items = [items[i] for i in perm[:n_val]]
    train_items = [items[i] for i in perm[n_val:]]
    dl_tr = torch.utils.data.DataLoader(InMemDistillSet(train_items, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(InMemDistillSet(val_items, False), batch_size=args.batch_size, num_workers=0)

    student = BeatTCNv3().to(device)
    print(f"[3/5] Train={len(train_items)} Val={len(val_items)} | BeatTCNv3 params={sum(p.numel() for p in student.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=len(dl_tr) * args.epochs, pct_start=0.12)

    best_pt, best_score, ep_done = os.path.join(args.out_dir, "beattcn_best.pt"), -1.0, 0
    for ep in range(args.epochs):
        elapsed = (time.time() - t_global) / 60.0
        if ep >= 10 and elapsed >= args.max_minutes:
            print(f"[3/5] Time budget ({elapsed:.1f}m) reached — exporting best checkpoint!", flush=True)
            break
        t_ep = time.time(); student.train(); tr_l = 0.0
        for mel, tgt, valid in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = unbiased_distill_loss(student(mel.to(device)), tgt.to(device), valid)
            loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step(); sched.step(); tr_l += loss.item()
        student.eval(); va_l = 0.0
        bf1s, df1s, d_precs, d_recs = [], [], [], []
        with torch.no_grad():
            for mel, tgt, valid in dl_va:
                out = student(mel.to(device))
                va_l += unbiased_distill_loss(out, tgt.to(device), valid).item()
                onp, tnp = out.cpu().numpy(), tgt.numpy()
                for bi, vi in enumerate(valid):
                    _, _, bf1, _, _ = peak_prf(onp[bi, :, 0], tnp[bi, :, 0], int(vi))
                    dp, dr, df1, _, _ = peak_prf(onp[bi, :, 1], tnp[bi, :, 1], int(vi))
                    bf1s.append(bf1); df1s.append(df1); d_precs.append(dp); d_recs.append(dr)
        bf1, df1 = float(np.mean(bf1s)), float(np.mean(df1s))
        dp_m, dr_m = float(np.mean(d_precs)), float(np.mean(d_recs))
        score = 0.50 * bf1 + 0.50 * df1; ep_done = ep + 1
        print(
            f"  ep {ep_done:2d}/{args.epochs} | tr={tr_l/len(dl_tr):.4f} va={va_l/len(dl_va):.4f} | "
            f"BeatF1={bf1:.3f} DownF1={df1:.3f} (P={dp_m:.2f} R={dr_m:.2f}) | {time.time()-t_ep:.0f}s tot={(time.time()-t_global)/60:.1f}m",
            flush=True,
        )
        if score > best_score:
            best_score = score; torch.save(student.state_dict(), best_pt)

    print("[4/5] Fusing BN (2D+1D) & exporting ONNX (FP32 + INT8 QDQ)...", flush=True)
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

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=160): self.data, self.i = data_items[:limit], 0
        def get_next(self):
            if self.i >= len(self.data): return None
            m = self.data[self.i][0]; self.i += 1
            return {"input_spectrogram": m.astype(np.float32)[None]}
        def rewind(self): self.i = 0

    quantize_static(
        fp32_path, int8_path, Calib(train_items), quant_format=QuantFormat.QDQ,
        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=[convs[0], convs[-1]],
    )

    print("[5/5] Evaluating INT8 vs FP32, speed, 4/4 grooves & silence/noise...", flush=True)
    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2; so2.inter_op_num_threads = 1
    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
    s_fp = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    s_i8 = ort.InferenceSession(int8_path, so2, providers=["CPUExecutionProvider"])
    s_i8_1 = ort.InferenceSession(int8_path, so1, providers=["CPUExecutionProvider"])
    assert [o.name for o in s_i8.get_outputs()] == ["beat", "downbeat"]

    x0 = val_items[0][0].astype(np.float32)[None]
    s_i8.run(None, {"input_spectrogram": x0}); s_i8_1.run(None, {"input_spectrogram": x0})
    t2, t1 = [], []
    for _ in range(25):
        ts = time.perf_counter(); s_i8.run(None, {"input_spectrogram": x0}); t2.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_i8_1.run(None, {"input_spectrogram": x0}); t1.append(time.perf_counter() - ts)
    ms2, ms1 = float(np.median(t2) * 1000), float(np.median(t1) * 1000)

    bf1_fp, df1_fp, bf1_i8, df1_i8, dp_i8, dr_i8, grid_drops = [], [], [], [], [], [], []
    n_bpm = n_bpm_ok = tot_dp = tot_dt = 0
    for mel_h, b_h, d_h, valid in val_items:
        xx = mel_h.astype(np.float32)[None]
        tb, td = b_h.astype(np.float32), d_h.astype(np.float32)
        bf, df = s_fp.run(None, {"input_spectrogram": xx})
        bi, di = s_i8.run(None, {"input_spectrogram": xx})
        bf, df, bi, di = bf[0], df[0], bi[0], di[0]
        bf1_fp.append(peak_prf(bf, tb, valid)[2]); df1_fp.append(peak_prf(df, td, valid)[2])
        bf1_i8.append(peak_prf(bi, tb, valid)[2])
        dp, dr, df1, np_d, nt_d = peak_prf(di, td, valid)
        df1_i8.append(df1); dp_i8.append(dp); dr_i8.append(dr); tot_dp += np_d; tot_dt += nt_d
        bpm_f, _ = bpm_of(bf[:valid]); bpm_i, _ = bpm_of(bi[:valid])
        if bpm_f is not None and bpm_i is not None:
            n_bpm += 1
            if abs(bpm_f - bpm_i) <= 0.6:
                n_bpm_ok += 1
            grid_drops.append(1.0 - peaks_agree(pick_peaks(bf[:valid]), pick_peaks(bi[:valid])))

    groove_lines = []
    for bpm in (95.0, 110.0, 120.0, 128.0, 140.0):
        ch, v = chunkify(app_mel(synth_groove(bpm, 24.0)))
        bo, do = s_i8.run(None, {"input_spectrogram": ch[None]})
        bo, do = bo[0, :v], do[0, :v]
        bpk = pick_peaks(bo); dpk = pick_peaks(do)
        pb, nb = bpm_of(bo); res = grid_residual_ms(bpk, bpm)
        exp_d = int(round(24.0 * bpm / 240.0))
        groove_lines.append(
            f"| {bpm:5.1f} | {str(pb):5s} | {nb:2d} | {len(dpk):2d} (exp ~{exp_d}) | {res:4.1f} ms | {bo.max():+5.2f} / {do.max():+5.2f} |"
        )
    # Silence check
    sil_ch, sil_v = chunkify(app_mel(np.zeros(int(SR * 20), np.float32)))
    sb, sd = s_i8.run(None, {"input_spectrogram": sil_ch[None]})
    sil_b, sil_d = len(pick_peaks(sb[0, :sil_v])), len(pick_peaks(sd[0, :sil_v]))

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    db_ratio = tot_dp / max(tot_dt, 1)
    summary_md = (
        f"## BeatTCN v3 (`beattcn_int8.onnx`)\n\n"
        f"- **File:** `beattcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`)\n"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (1500 frames):** `{ms2:.1f} ms` (2t) / `{ms1:.1f} ms` (1t)\n"
        f"- **Val FP32 vs Teacher ({args.teacher}):** Beat F1 = `{np.mean(bf1_fp):.3f}`, Downbeat F1 = `{np.mean(df1_fp):.3f}`\n"
        f"- **Val INT8 vs Teacher ({args.teacher}):** Beat F1 = `{np.mean(bf1_i8):.3f}`, Downbeat F1 = `{np.mean(df1_i8):.3f}` (P=`{np.mean(dp_i8):.3f}`, R=`{np.mean(dr_i8):.3f}`, count ratio=`{db_ratio:.2f}x`)\n"
        f"- **FP32 vs INT8 BPM match (±0.6):** `{n_bpm_ok}/{n_bpm}` (grid drop: `{np.mean(grid_drops)*100 if grid_drops else 0:.2f}%`)\n"
        f"- **Silence check (20s):** `{sil_b}` beats, `{sil_d}` downbeats\n"
        f"- **Dataset & Training:** `fma_{used_ds}`, train `{len(train_items)}`, val `{len(val_items)}`, epochs `{ep_done}/{args.epochs}`, total `{(time.time()-t_global)/60:.1f} min`\n\n"
        f"### Synthetic 4/4 Groove Check (24s)\n"
        f"| True BPM | Pred BPM | Beats | Downbeats | Res ms | max(b) / max(d) |\n|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(groove_lines) + "\n"
    )
    with open(os.path.join(args.out_dir, "beattcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)


if __name__ == "__main__":
    main()
