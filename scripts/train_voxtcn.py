#!/usr/bin/env python3
"""KittyTune VoxTCN v3 (2D Spectral Frontend + Depthwise-Separable TCN + Parallel SCNet + FMA-medium).
Fixes v2 mediocre ROC-AUC (0.809) via:
  1) 2D time-frequency CNN frontend (extracts vocal harmonics, vibrato, formants vs synths/guitars)
  2) FMA-medium (~1800 clean CC BY/CC0 songs) with 2-process parallel SCNet labeling
     (or 2 non-overlapping 11s windows per clip if falling back to fma_small)
  3) Aligned & smoothed vocadito synthetic mixes (5x SNR diversity) + pitch-shift & SpecAugment
Drop-in MIT replacement for Syvenu: mel [1, T, 128] -> presence [1, T].
"""
import argparse, copy, glob, hashlib, inspect, math, os, shutil, subprocess, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, onnx, onnxruntime as ort, pandas as pd, soundfile as sf, soxr, torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SR, N_FFT, HOP, N_MELS, FPS, CHUNK = 22050, 1024, 441, 128, 50.0, 1500
T_FFT, T_HOP, T_FRAMES = 4096, 1024, 476
SEG_SAMP = 485100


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


def scnet_spec(mono44):
    """Exact SCNet STFT contract: n_fft=4096, hop=1024, no window, /64.0, reflect pad."""
    seg = min(len(mono44), SEG_SAMP)
    x = mono44[:seg].astype(np.float64)
    mean, std = x.mean(), max(x.std(), 1e-5)
    norm = (x - mean) / std
    pad = T_FFT // 2
    padded = np.zeros((T_FRAMES - 1) * T_HOP + T_FFT, np.float64)
    padded[pad:pad + seg] = norm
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
    return np.array([
        share[int(f * fps_stft / 10):max(int(f * fps_stft / 10) + 1, int((f + 1) * fps_stft / 10))].mean()
        for f in range(steps)
    ], np.float32)


# Parallel SCNet worker globals
_WORKER_SESS = None


def _init_scnet_worker(scnet_path, threads):
    global _WORKER_SESS
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    _WORKER_SESS = ort.InferenceSession(scnet_path, so, providers=["CPUExecutionProvider"])


def _label_one_clip(args_tuple):
    path, dual_window = args_tuple
    try:
        x44 = load44(path)
        zone = min(len(x44), 30 * 44100)
        if zone < 44100 * 12:
            return None
        mel_full = app_mel(soxr.resample(x44[:zone], 44100, SR))
        take = min(mel_full.shape[0], CHUNK)
        chunk = np.zeros((CHUNK, N_MELS), np.float32)
        chunk[:take] = mel_full[:take]
        tgt = np.full(CHUNK, -1.0, np.float32)

        if dual_window and zone >= 44100 * 26:
            starts = [int(2 * 44100), int(15 * 44100)]
        else:
            starts = [(zone - SEG_SAMP) // 2 if zone >= SEG_SAMP else 0]

        max_share = 0.0
        for st in starts:
            seg = x44[st:st + SEG_SAMP]
            share = vocal_share(seg, _WORKER_SESS)
            if share.size == 0:
                continue
            max_share = max(max_share, float(share.max()))
            st_f = int(round(st / 44100.0 * FPS))
            seg_f = min(int(round(len(seg) / 44100.0 * FPS)), CHUNK - st_f)
            if seg_f > 0:
                tgt[st_f:st_f + seg_f] = np.interp(np.arange(seg_f) / FPS, np.arange(share.size) / 10.0, share)
        if (tgt[:take] >= 0).sum() < 100:
            return None
        return (chunk.astype(np.float16), tgt, int(take), max_share, path)
    except Exception:
        return None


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
            rng = np.random.default_rng(1)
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
    """Compact 2D time-frequency frontend: [B, T, 128] -> [B, out_c, T].
    Extracts 2D harmonic/formant patterns (critical for singing voice vs synth/guitar).
    """
    def __init__(self, out_c=256, c1=16, c2=24, c3=32):
        super().__init__()
        self.c1 = torch.nn.Conv2d(1, c1, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n1 = torch.nn.BatchNorm2d(c1)
        self.c2 = torch.nn.Conv2d(c1, c2, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n2 = torch.nn.BatchNorm2d(c2)
        self.c3 = torch.nn.Conv2d(c2, c3, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False)
        self.n3 = torch.nn.BatchNorm2d(c3)
        self.pool = torch.nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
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
    def __init__(self, c, dil, drop=0.15):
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


class VoxTCNv3(torch.nn.Module):
    def __init__(self, width=256, drop=0.15):
        super().__init__()
        self.front = FastSpec2D(out_c=width, c1=16, c2=24, c3=32)
        self.blocks = torch.nn.ModuleList([DSBlock(width, d, drop) for d in (1, 2, 4, 8, 16, 32, 64, 128)])
        self.head = torch.nn.Conv1d(width, 1, 1)

    def forward(self, x):
        h = self.front(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).transpose(1, 2)

    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.front.fuse()
        for b in m.blocks:
            b.fuse()
        return m


class VoxExport(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, mel):
        return torch.sigmoid(self.net(mel))[:, :, 0]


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


class InMemVoxSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        mel_h, tgt_orig, valid, _ = self.items[i]
        mel = mel_h.astype(np.float32).copy()
        tgt = tgt_orig.astype(np.float32).copy()
        if self.train:
            # 1) Random pitch shift (±2 mel bins) — vocal range generalization
            if np.random.rand() < 0.45:
                fsh = int(np.random.choice([-2, -1, 1, 2]))
                mel[:valid] = freq_shift_mel(mel[:valid], fsh)
            # 2) Gain/bias jitter + light noise
            mel[:valid] = np.clip(
                mel[:valid] * float(np.random.uniform(0.90, 1.10)) + float(np.random.uniform(-0.15, 0.15)),
                0.0, None,
            )
            mel[:valid] += np.random.randn(valid, N_MELS).astype(np.float32) * 0.015
            # 3) SpecAugment: thin frequency mask + tiny time mask
            if np.random.rand() < 0.35:
                w = int(np.random.randint(4, 12)); f0 = int(np.random.randint(0, N_MELS - w))
                mel[:valid, f0:f0 + w] = 0.0
            if valid > 200 and np.random.rand() < 0.25:
                tw = int(np.random.randint(10, 40)); t0 = int(np.random.randint(0, valid - tw))
                mel[t0:t0 + tw] = 0.0
                tgt[t0:t0 + tw] = -1.0
        return torch.from_numpy(mel), torch.from_numpy(tgt)


def masked_bce(pred, tgt):
    m = tgt >= 0
    if m.sum() == 0:
        return None
    return torch.nn.functional.binary_cross_entropy_with_logits(pred.squeeze(-1)[m], tgt[m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/kt_vox")
    ap.add_argument("--out-dir", default="out_voxtcn")
    ap.add_argument("--dataset", default="medium", choices=["medium", "small"])
    ap.add_argument("--max-tracks", type=int, default=1800)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=305.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_cpus = max(1, os.cpu_count() or 4)
    if device == "cpu":
        torch.set_num_threads(n_cpus)
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== VoxTCN v3 | device={device} | cpus={n_cpus} | free={shutil.disk_usage(args.work_dir).free/1e9:.1f} GB ===", flush=True)

    files, used_ds = prepare_fma_clean(args.work_dir, args.max_tracks, args.dataset)
    scnet_path = os.path.join(args.work_dir, "scnet.int8.onnx")
    if not os.path.exists(scnet_path):
        print("[2/5] Downloading SCNet teacher (MIT)...", flush=True)
        download_file("https://huggingface.co/sneoww98/KittyTune-AutoMix/resolve/main/scnet.int8.onnx", scnet_path)

    # If on small dataset (<=1005 tracks), label TWO non-overlapping 11s windows per track!
    dual_window = (used_ds == "small") or (len(files) <= 1050)
    n_workers = 2 if n_cpus >= 4 else 1
    threads_per_worker = max(1, n_cpus // n_workers)
    print(
        f"[2/5] Labeling {len(files)} clips (fma_{used_ds}, dual_window={dual_window}) "
        f"with SCNet ({n_workers} workers x {threads_per_worker}t)...",
        flush=True,
    )

    real_items, clean_beds = [], []
    t0 = time.time()
    label_cap_min = min(135.0, args.max_minutes * 0.46)
    tasks = [(f, dual_window) for f in files]
    done_cnt = 0
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_scnet_worker, initargs=(scnet_path, threads_per_worker)
    ) as ex:
        futs = [ex.submit(_label_one_clip, tk) for tk in tasks]
        for fut in as_completed(futs):
            done_cnt += 1
            res = fut.result()
            if res is not None:
                mel_h, tgt, take, max_sh, fpath = res
                real_items.append((mel_h, tgt, take, False))
                if len(clean_beds) < 120 and max_sh < 0.18:
                    clean_beds.append(fpath)
                if len(real_items) % 150 == 0:
                    r = (time.time() - t0) / len(real_items)
                    rem = max(0, len(files) - done_cnt)
                    print(f"  labeled {len(real_items)}/{len(files)} ({r:.2f} s/clip eff, ETA {r*rem/60:.1f}m)", flush=True)
            if (time.time() - t_global) / 60.0 > label_cap_min and len(real_items) >= 600:
                print(f"[2/5] Labeling cap ({label_cap_min:.0f}m) reached at {len(real_items)} clips.", flush=True)
                for rem_f in futs:
                    rem_f.cancel()
                break

    print(f"[2/5] SCNet done: {len(real_items)} clips | clean instrumental beds: {len(clean_beds)} | {(time.time()-t_global)/60:.1f}m", flush=True)
    assert len(real_items) >= 200

    # Aligned & smoothed vocadito synthetic vocal mixes (5 mixes per vocal clip = ~200 mixes)
    synth_items = []
    try:
        import mirdata
        voc_dir = os.path.join(args.work_dir, "vocadito")
        os.makedirs(voc_dir, exist_ok=True)
        dset = mirdata.initialize("vocadito", data_home=voc_dir, version="default")
        dset.download()
        voc_clips = []
        for tid in dset.track_ids:
            y, s = sf.read(dset.track(tid).audio_path, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            voc_clips.append((np.asarray(y, np.float32), s))
        if voc_clips and clean_beds:
            rng = np.random.default_rng(0)
            pad = N_FFT // 2
            for k, (y, s) in enumerate(voc_clips):
                y22 = y if s == SR else soxr.resample(y, s, SR)
                y22 = y22 / (np.abs(y22).max() + 1e-9)
                for j in range(5):
                    bed22 = soxr.resample(load44(clean_beds[(k * 5 + j) % len(clean_beds)]), 44100, SR)[:int(30 * SR)]
                    if len(bed22) < 12 * SR:
                        continue
                    bed22 = bed22 / (np.abs(bed22).max() + 1e-9)
                    v_gain = float(rng.uniform(0.20, 0.85))
                    b_gain = float(rng.uniform(0.45, 0.85))
                    mix_len = min(int(30 * SR), len(y22) + int(10 * SR))
                    start = int(rng.integers(0, max(1, mix_len - len(y22))))
                    mix = np.zeros(mix_len, np.float32)
                    voc_sig = np.zeros(mix_len, np.float32)
                    seg = y22[:mix_len - start] * v_gain
                    mix[start:start + len(seg)] += seg
                    voc_sig[start:start + len(seg)] = seg
                    L = min(len(mix), len(bed22))
                    mix[:L] += bed22[:L] * b_gain
                    peak = np.abs(mix).max() + 1e-9
                    mel = app_mel(mix / peak * 0.9)
                    chunk = np.zeros((CHUNK, N_MELS), np.float32)
                    take = min(mel.shape[0], CHUNK)
                    chunk[:take] = mel[:take]
                    # Center-align voc_sig exactly like app_mel (reflect pad by N_FFT//2)
                    vp = np.concatenate([voc_sig[pad:0:-1], voc_sig, voc_sig[-2:-2 - pad:-1]])
                    fr = min((len(vp) - N_FFT) // HOP + 1, CHUNK)
                    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(fr)[:, None]
                    v_rms = np.sqrt(np.mean((vp[idx] / peak * 0.9) ** 2, axis=1) + 1e-12)
                    # Smooth soft vocal presence over 5 frames (~100ms, matching SCNet's 10Hz targets)
                    raw_p = np.clip((v_rms - 0.012) / 0.045, 0.0, 1.0).astype(np.float32)
                    sm_p = np.convolve(raw_p, np.ones(5, np.float32) / 5.0, mode="same")
                    tgt = np.full(CHUNK, -1.0, np.float32)
                    tgt[:fr] = sm_p
                    synth_items.append((chunk.astype(np.float16), tgt, int(take), True))
            print(f"[2/5] Added {len(synth_items)} aligned vocadito synthetic mixes", flush=True)
    except Exception as e:
        print(f"[2/5] vocadito skipped: {e}", flush=True)

    shutil.rmtree(os.path.join(args.work_dir, "fma_clean_mp3"), ignore_errors=True)
    shutil.rmtree(os.path.join(args.work_dir, "vocadito"), ignore_errors=True)

    r_perm = np.random.default_rng(0).permutation(len(real_items))
    n_val_r = min(160, max(80, int(len(real_items) * 0.10)))
    val_real = [real_items[i] for i in r_perm[:n_val_r]]
    train_items = [real_items[i] for i in r_perm[n_val_r:]] + synth_items
    dl_tr = torch.utils.data.DataLoader(InMemVoxSet(train_items, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(InMemVoxSet(val_real, False), batch_size=args.batch_size, num_workers=0)

    student = VoxTCNv3().to(device)
    print(f"[3/5] Train={len(train_items)} (real={len(real_items)-n_val_r}, synth={len(synth_items)}) Val_real={len(val_real)} | params={sum(p.numel() for p in student.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=len(dl_tr) * args.epochs, pct_start=0.12)

    best_pt, best_auc, ep_done = os.path.join(args.out_dir, "voxtcn_best.pt"), -1.0, 0
    best_va = 1e9
    for ep in range(args.epochs):
        elapsed = (time.time() - t_global) / 60.0
        if ep >= 10 and elapsed >= args.max_minutes:
            print(f"[3/5] Time budget ({elapsed:.1f}m) reached — exporting best checkpoint!", flush=True)
            break
        t_ep = time.time(); student.train(); tr_l, nb_tr = 0.0, 0
        for mel, tgt in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = masked_bce(student(mel.to(device)), tgt.to(device))
            if loss is None:
                continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step(); sched.step(); tr_l += loss.item(); nb_tr += 1
        student.eval(); va_l, nb_va = 0.0, 0
        ys_ep, ps_ep = [], []
        with torch.no_grad():
            for mel, tgt in dl_va:
                logits = student(mel.to(device))
                loss = masked_bce(logits, tgt.to(device))
                if loss is not None:
                    va_l += loss.item(); nb_va += 1
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                tnp = tgt.numpy()
                m = tnp >= 0
                if m.any():
                    ys_ep.append((tnp[m] >= 0.5))
                    ps_ep.append(probs[m])
        va_l /= max(nb_va, 1)
        ep_auc = float(roc_auc_score(np.concatenate(ys_ep), np.concatenate(ps_ep)))
        ep_done = ep + 1
        print(
            f"  ep {ep_done:2d}/{args.epochs} | tr={tr_l/max(nb_tr,1):.4f} va={va_l:.4f} | "
            f"Real ROC-AUC={ep_auc:.3f} | {time.time()-t_ep:.0f}s tot={(time.time()-t_global)/60:.1f}m",
            flush=True,
        )
        if ep_auc > best_auc:
            best_auc = ep_auc; best_va = va_l
            torch.save(student.state_dict(), best_pt)

    print("[4/5] Fusing BN (2D+1D) & exporting dynamic-T ONNX (FP32 + INT8 QDQ)...", flush=True)
    student.load_state_dict(torch.load(best_pt, map_location="cpu"))
    exp_net = VoxExport(student.fuse_for_export()).cpu().eval()
    fp32_path = os.path.join(args.out_dir, "voxtcn_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "voxtcn_int8.onnx")
    kw = dict(opset_version=17, input_names=["mel"], output_names=["presence"],
              dynamic_axes={"mel": {1: "T"}, "presence": {1: "T"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(exp_net, torch.randn(1, 1200, N_MELS), fp32_path, **kw)

    gm = onnx.load(fp32_path)
    convs = [n.name for n in gm.graph.node if n.op_type == "Conv"]
    assert len(convs) >= 4 and not any(n.op_type == "BatchNormalization" for n in gm.graph.node)

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=150): self.data, self.i = data_items[:limit], 0
        def get_next(self):
            if self.i >= len(self.data): return None
            m, _, v, _ = self.data[self.i]; self.i += 1
            return {"mel": m[:min(int(v), 1200)].astype(np.float32)[None]}
        def rewind(self): self.i = 0

    quantize_static(
        fp32_path, int8_path, Calib(train_items), quant_format=QuantFormat.QDQ,
        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=[convs[0], convs[-1]],
    )

    print("[5/5] Evaluating real-music ROC-AUC, PR-AUC, F1, dynamic-T & speed...", flush=True)
    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2; so2.inter_op_num_threads = 1
    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
    s_fp = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    s_i8 = ort.InferenceSession(int8_path, so2, providers=["CPUExecutionProvider"])
    s_i8_1 = ort.InferenceSession(int8_path, so1, providers=["CPUExecutionProvider"])
    for tl in (500, 1000, 1200, 1500):
        assert s_i8.run(None, {"mel": np.zeros((1, tl, N_MELS), np.float32)})[0].shape == (1, tl)

    ln0 = min(val_real[0][2], 1200)
    xq = val_real[0][0][:ln0].astype(np.float32)[None]
    max_dp = float(np.abs(s_fp.run(None, {"mel": xq})[0] - s_i8.run(None, {"mel": xq})[0]).max())

    agree = nfr = 0; ys, ps_i8, ps_fp = [], [], []
    for mel_h, tgt, valid, _ in val_real:
        ln = min(int(valid), 1200)
        if ln >= 100:
            xq2 = mel_h[:ln].astype(np.float32)[None]
            a, b_ = s_fp.run(None, {"mel": xq2})[0][0], s_i8.run(None, {"mel": xq2})[0][0]
            agree += int(((a >= 0.5) == (b_ >= 0.5)).sum()); nfr += ln
        sel = tgt[:valid] >= 0
        if sel.sum() >= 50:
            pf = s_fp.run(None, {"mel": mel_h[:valid].astype(np.float32)[None]})[0][0][:valid]
            pi = s_i8.run(None, {"mel": mel_h[:valid].astype(np.float32)[None]})[0][0][:valid]
            ys.append((tgt[:valid] >= 0.5)[sel])
            ps_fp.append(pf[sel]); ps_i8.append(pi[sel])
    agree_pct = 100.0 * agree / max(nfr, 1)
    y_all = np.concatenate(ys)
    p_fp, p_i8 = np.concatenate(ps_fp), np.concatenate(ps_i8)
    auc_fp = float(roc_auc_score(y_all, p_fp))
    auc_i8 = float(roc_auc_score(y_all, p_i8))
    ap_i8 = float(average_precision_score(y_all, p_i8))
    f1_i8 = float(f1_score(y_all, p_i8 >= 0.5))
    pos_pct = float(y_all.mean()) * 100.0

    # Silence check (should output near 0.0)
    sil_p = s_i8.run(None, {"mel": np.zeros((1, 1000, N_MELS), np.float32)})[0][0]
    sil_max = float(sil_p.max())

    s_i8.run(None, {"mel": xq}); s_i8_1.run(None, {"mel": xq})
    t2, t1 = [], []
    for _ in range(25):
        ts = time.perf_counter(); s_i8.run(None, {"mel": xq}); t2.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_i8_1.run(None, {"mel": xq}); t1.append(time.perf_counter() - ts)
    ms2, ms1 = float(np.median(t2) * 1000), float(np.median(t1) * 1000)

    # Pick a validation clip that actually has vocals for a meaningful curve plot
    best_vis = max(val_real[:40], key=lambda it: float((it[1][:it[2]] >= 0.5).mean()))
    mel_h, tgt, v, _ = best_vis
    p_plot = s_i8.run(None, {"mel": mel_h[:v].astype(np.float32)[None]})[0][0][:v]
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(v) / FPS, np.where(tgt[:v] >= 0, tgt[:v], np.nan), label="SCNet (teacher)", alpha=0.65)
    plt.plot(np.arange(v) / FPS, p_plot, label="VoxTCN v3 INT8", alpha=0.9)
    plt.xlabel("seconds"); plt.ylim(-0.05, 1.05); plt.legend(); plt.title("Vocal activity curve (real val clip)")
    plt.savefig(os.path.join(args.out_dir, "voxtcn_curve.png"), dpi=120, bbox_inches="tight"); plt.close()

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    summary_md = (
        f"## VoxTCN v3 (`voxtcn_int8.onnx`)\n\n"
        f"- **File:** `voxtcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`)\n"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (~{ln0/FPS:.0f}s):** `{ms2:.1f} ms` (2t) / `{ms1:.1f} ms` (1t)\n"
        f"- **Real-music Val (FP32 / INT8):** ROC-AUC = `{auc_fp:.3f}` / **`{auc_i8:.3f}`**, PR-AUC = `{ap_i8:.3f}`, F1@0.5 = `{f1_i8:.3f}` (pos frames: `{pos_pct:.0f}%`)\n"
        f"- **FP32 vs INT8 parity:** `{agree_pct:.2f}%` frames agree, `max |Δpresence| = {max_dp:.4f}` | Silence max: `{sil_max:.3f}`\n"
        f"- **Dataset & Training:** `fma_{used_ds}` (dual_window={dual_window}), train `{len(train_items)}` (synth `{len(synth_items)}`), val `{len(val_real)}`, val loss `{best_va:.4f}`, epochs `{ep_done}/{args.epochs}`, total `{(time.time()-t_global)/60:.1f} min`\n"
    )
    with open(os.path.join(args.out_dir, "voxtcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)


if __name__ == "__main__":
    main()
