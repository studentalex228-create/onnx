#!/usr/bin/env python3
"""KittyTune BeatTCN v2 (Depthwise-Separable TCN + BN-fold + weighted downbeat loss).
Drop-in MIT replacement for Nirovi: input_spectrogram [1,1500,128] -> beat [1,1500], downbeat [1,1500].
"""
import argparse, copy, glob, hashlib, inspect, math, os, shutil, subprocess, time, zipfile
import numpy as np, onnx, onnxruntime as ort, pandas as pd, soundfile as sf, soxr, torch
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
    subprocess.run(["wget", "-q", "--tries=5", "--timeout=30", "--retry-connrefused", url, "-O", dst], check=True)

def prepare_fma_clean(work_dir, max_tracks):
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
    if not existing:
        arch_path = os.path.join(work_dir, "fma_small.zip")
        print("[1/5] Downloading fma_small.zip (~7.2 GB)...", flush=True)
        download_file("https://os.unil.cloud.switch.ch/fma/fma_small.zip", arch_path)
        extracted = 0
        with zipfile.ZipFile(arch_path, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".mp3"):
                    continue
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
        print(f"[1/5] Extracted {extracted} clean MP3s (zip deleted)", flush=True)
        existing = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    return existing[:max_tracks]

class DSBlock(torch.nn.Module):
    def __init__(self, c, dil, drop=0.1):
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

class BeatTCN(torch.nn.Module):
    def __init__(self, width=256, gwidth=192, drop=0.1):
        super().__init__()
        self.stem_c = torch.nn.Conv1d(N_MELS, width, 1, bias=False)
        self.stem_n = torch.nn.BatchNorm1d(width)
        self.local = torch.nn.ModuleList([DSBlock(width, d, drop) for d in (1, 2, 4, 8, 16, 32, 64, 128)])
        self.gate_c = torch.nn.Conv1d(width, gwidth, 1, bias=False)
        self.gate_n = torch.nn.BatchNorm1d(gwidth)
        self.glob = torch.nn.ModuleList([DSBlock(gwidth, d, drop) for d in (64, 128, 256, 512)])
        self.head = torch.nn.Conv1d(gwidth, 2, 1)
    def forward(self, x):
        h = torch.relu(self.stem_n(self.stem_c(x.transpose(1, 2))))
        for b in self.local: h = b(h)
        h = torch.relu(self.gate_n(self.gate_c(h)))
        for b in self.glob: h = b(h)
        return self.head(h).transpose(1, 2)
    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.stem_c = torch.nn.utils.fuse_conv_bn_eval(m.stem_c, m.stem_n); m.stem_n = torch.nn.Identity()
        m.gate_c = torch.nn.utils.fuse_conv_bn_eval(m.gate_c, m.gate_n); m.gate_n = torch.nn.Identity()
        for b in list(m.local) + list(m.glob): b.fuse()
        return m

class BeatTCNExport(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        y = self.m(x); return y[:, :, 0], y[:, :, 1]

def pick_peaks(logits, thresh=0.0):
    n = len(logits)
    peaks = [i for i in range(n) if logits[i] > thresh and logits[i] >= logits[max(0, i-3):min(n, i+4)].max()]
    dedup, idx = [], 0
    while idx < len(peaks):
        mean, c = peaks[idx], 1
        while idx + 1 < len(peaks) and peaks[idx + 1] - mean <= 1.0:
            idx += 1; c += 1; mean += (peaks[idx] - mean) / c
        dedup.append(int(round(mean))); idx += 1
    sp = []
    for f in dedup:
        if not sp or f - sp[-1] >= 12: sp.append(f)
        elif logits[f] > logits[sp[-1]]: sp[-1] = f
    out = []
    for f in sp:
        if f <= 0 or f + 1 >= n: out.append(float(f)); continue
        l, c, r2 = logits[f - 1], logits[f], logits[f + 1]
        den = l - 2 * c + r2
        out.append(f if abs(den) <= 1e-9 else f + max(-0.5, min(0.5, 0.5 * (l - r2) / den)))
    return out

def peak_f1(pred_logits, tgt_logits, valid, tol_s=0.070):
    hi = max(valid - BORDER, BORDER + 1)
    p = np.asarray(pick_peaks(pred_logits[BORDER:hi]), np.float64) / FPS
    t = np.asarray(pick_peaks(tgt_logits[BORDER:hi]), np.float64) / FPS
    if len(p) == 0 and len(t) == 0: return 1.0
    if len(p) == 0 or len(t) == 0: return 0.0
    used = np.zeros(len(t), dtype=bool); tp = 0
    for pi in p:
        d = np.abs(t - pi); d[used] = 1e9; j = int(np.argmin(d))
        if d[j] <= tol_s: used[j] = True; tp += 1
    return 2.0 * tp / (len(p) + len(t))

def bpm_of(logits):
    pk = pick_peaks(logits)
    if len(pk) < 8: return None, len(pk)
    return round(60.0 / float(np.median(np.diff(pk)) / FPS), 1), len(pk)

def peaks_agree(pa, pb, tol_s=0.028):
    pa, pb = np.asarray(pa, np.float64) / FPS, np.asarray(pb, np.float64) / FPS
    if len(pa) == 0 or len(pb) == 0: return 0.0
    return float(np.mean([np.min(np.abs(pb - p)) <= tol_s for p in pa]))

class InMemDistillSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        mel_h, beat_h, down_h, valid = self.items[i]
        mel = mel_h.astype(np.float32).copy()
        tgt = np.stack([beat_h, down_h], axis=-1).astype(np.float32)
        if self.train:
            if valid > 950 and np.random.rand() < 0.45:
                nl = int(np.random.randint(850, valid))
                st = int(np.random.randint(0, valid - nl + 1))
                m2 = np.zeros_like(mel); t2 = np.full_like(tgt, -12.0)
                m2[:nl] = mel[st:st + nl]; t2[:nl] = tgt[st:st + nl]
                mel, tgt, valid = m2, t2, nl
            mel[:valid] = np.clip(mel[:valid] * float(np.random.uniform(0.92, 1.08)) + float(np.random.uniform(-0.12, 0.12)), 0.0, None)
            mel[:valid] += np.random.randn(valid, N_MELS).astype(np.float32) * 0.015
            if np.random.rand() < 0.30:
                w = int(np.random.randint(4, 11)); f0 = int(np.random.randint(0, N_MELS - w))
                mel[:valid, f0:f0 + w] = 0.0
        return torch.from_numpy(mel), torch.from_numpy(tgt), valid

def distill_loss(pred, tgt, valid):
    m = torch.zeros_like(pred[:, :, 0])
    for bi, v in enumerate(valid):
        m[bi, BORDER:max(int(v) - BORDER, BORDER + 1)] = 1.0
    m = m.bool()
    pb, pd = pred[:, :, 0][m], pred[:, :, 1][m]
    tb, td = tgt[:, :, 0][m], tgt[:, :, 1][m]
    wb = 1.0 + 5.0 * (tb > -2.0).float()
    wd = 1.0 + 14.0 * (td > -2.0).float()
    reg_b = (wb * torch.nn.functional.smooth_l1_loss(pb, tb, reduction="none")).mean()
    reg_d = (wd * torch.nn.functional.smooth_l1_loss(pd, td, reduction="none")).mean()
    bce_b = (wb * torch.nn.functional.binary_cross_entropy_with_logits(pb, torch.sigmoid(tb), reduction="none")).mean()
    bce_d = (wd * torch.nn.functional.binary_cross_entropy_with_logits(pd, torch.sigmoid(td), reduction="none")).mean()
    return 0.5 * (reg_b + 1.5 * reg_d) + 2.0 * (bce_b + 1.5 * bce_d)

def synth_groove(bpm, dur=24.0):
    rng = np.random.default_rng(7)
    n = int(SR * dur); t = np.arange(n) / SR; bs = 60.0 / bpm; ph = t % bs; bi = (t / bs).astype(int)
    kick = np.where(bi % 4 == 0, 1.2, 0.75) * np.exp(-ph * 22) * np.sin(2 * np.pi * (48 + 110 * np.exp(-ph * 45)) * ph)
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
    ap.add_argument("--teacher", default="final0", choices=["final0", "small0"])
    ap.add_argument("--max-tracks", type=int, default=1005)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-minutes", type=float, default=290.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== BeatTCN v2 | device={device} | cpus={os.cpu_count()} | free={shutil.disk_usage(args.work_dir).free/1e9:.1f} GB ===", flush=True)

    from beat_this.preprocessing import LogMelSpect
    from beat_this.inference import load_model
    x_chk = (np.random.randn(SR * 20) * 0.3).astype(np.float32)
    a_chk, b_chk = app_mel(x_chk), LogMelSpect()(torch.from_numpy(x_chk)).numpy()
    if b_chk.shape[0] == N_MELS and b_chk.shape[1] != N_MELS: b_chk = b_chk.T
    assert float(np.abs(a_chk - b_chk[:len(a_chk)]).max()) < 0.05, "Mel mismatch"

    files = prepare_fma_clean(args.work_dir, args.max_tracks)
    print(f"[2/5] Labeling {len(files)} clips with Beat This! {args.teacher}...", flush=True)
    teacher = load_model(args.teacher).to(device).eval()
    items, t0, n_skip = [], time.time(), 0
    for idx_f, f in enumerate(files):
        if (time.time() - t_global) / 60.0 > args.max_minutes * 0.45 and len(items) >= 350:
            print(f"Teacher time cap reached at {len(items)} clips.", flush=True); break
        try:
            x = load_mono22(f)[:int(32 * SR)]
            if len(x) < int(10 * SR): n_skip += 1; continue
            chunk, valid = chunkify(app_mel(x))
            with torch.no_grad():
                o = teacher(torch.from_numpy(chunk)[None].to(device))
            b_log = o["beat"][0].cpu().numpy().astype(np.float16)
            d_log = o["downbeat"][0].cpu().numpy().astype(np.float16)
            if not (np.isfinite(b_log).all() and np.isfinite(d_log).all()): n_skip += 1; continue
            items.append((chunk.astype(np.float16), b_log, d_log, int(valid)))
            if len(items) % 100 == 0:
                r = (time.time() - t0) / len(items)
                print(f"  labeled {len(items)}/{len(files)} ({r:.2f} s/clip, ETA {r*(len(files)-idx_f-1)/60:.1f}m)", flush=True)
        except Exception:
            n_skip += 1
    del teacher
    shutil.rmtree(os.path.join(args.work_dir, "fma_clean_mp3"), ignore_errors=True)
    print(f"[2/5] Teacher done: {len(items)} clips in RAM (skip {n_skip})", flush=True)
    assert len(items) >= 150

    perm = np.random.default_rng(0).permutation(len(items))
    n_val = min(120, max(60, int(len(items) * 0.12)))
    val_items = [items[i] for i in perm[:n_val]]
    train_items = [items[i] for i in perm[n_val:]]
    dl_tr = torch.utils.data.DataLoader(InMemDistillSet(train_items, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(InMemDistillSet(val_items, False), batch_size=args.batch_size, num_workers=0)

    student = BeatTCN().to(device)
    print(f"[3/5] Train={len(train_items)} Val={len(val_items)} | params={sum(p.numel() for p in student.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=len(dl_tr) * args.epochs, pct_start=0.15)
    best_pt, best_score, ep_done = os.path.join(args.out_dir, "beattcn_best.pt"), -1.0, 0
    for ep in range(args.epochs):
        if ep >= 8 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            print("Time budget reached — exporting best checkpoint!", flush=True); break
        t_ep = time.time(); student.train(); tr_l = 0.0
        for mel, tgt, valid in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = distill_loss(student(mel.to(device)), tgt.to(device), valid)
            loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step(); sched.step(); tr_l += loss.item()
        student.eval(); va_l = 0.0; bf1s, df1s = [], []
        with torch.no_grad():
            for mel, tgt, valid in dl_va:
                out = student(mel.to(device)); va_l += distill_loss(out, tgt.to(device), valid).item()
                onp, tnp = out.cpu().numpy(), tgt.numpy()
                for bi, vi in enumerate(valid):
                    bf1s.append(peak_f1(onp[bi, :, 0], tnp[bi, :, 0], int(vi)))
                    df1s.append(peak_f1(onp[bi, :, 1], tnp[bi, :, 1], int(vi)))
        bf1, df1 = float(np.mean(bf1s)), float(np.mean(df1s))
        score = 0.55 * bf1 + 0.45 * df1; ep_done = ep + 1
        print(f"  ep {ep_done:2d}/{args.epochs} | tr={tr_l/len(dl_tr):.4f} va={va_l/len(dl_va):.4f} | BeatF1={bf1:.3f} DownF1={df1:.3f} | {time.time()-t_ep:.0f}s", flush=True)
        if score > best_score:
            best_score = score; torch.save(student.state_dict(), best_pt)

    print("[4/5] Fusing BN & exporting ONNX (FP32 + INT8 QDQ)...", flush=True)
    student.load_state_dict(torch.load(best_pt, map_location="cpu"))
    exp_net = BeatTCNExport(student.fuse_for_export()).cpu().eval()
    fp32_path = os.path.join(args.out_dir, "beattcn_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "beattcn_int8.onnx")
    kw = dict(opset_version=17, input_names=["input_spectrogram"], output_names=["beat", "downbeat"])
    if "dynamo" in inspect.signature(torch.onnx.export).parameters: kw["dynamo"] = False
    torch.onnx.export(exp_net, torch.randn(1, CHUNK, N_MELS), fp32_path, **kw)

    gm = onnx.load(fp32_path)
    convs = [n.name for n in gm.graph.node if n.op_type == "Conv"]
    assert len(convs) >= 2 and not any(n.op_type == "BatchNormalization" for n in gm.graph.node)

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=150): self.data, self.i = data_items[:limit], 0
        def get_next(self):
            if self.i >= len(self.data): return None
            m = self.data[self.i][0]; self.i += 1
            return {"input_spectrogram": m.astype(np.float32)[None]}
        def rewind(self): self.i = 0

    quantize_static(fp32_path, int8_path, Calib(train_items), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=[convs[0], convs[-1]])

    print("[5/5] Evaluating INT8 vs FP32, speed, and 4/4 grooves...", flush=True)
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

    bf1_fp, df1_fp, bf1_i8, df1_i8, grid_drops = [], [], [], [], []
    n_bpm = n_bpm_ok = 0
    for mel_h, b_h, d_h, valid in val_items:
        xx = mel_h.astype(np.float32)[None]
        tb, td = b_h.astype(np.float32), d_h.astype(np.float32)
        bf, df = s_fp.run(None, {"input_spectrogram": xx})
        bi, di = s_i8.run(None, {"input_spectrogram": xx})
        bf, df, bi, di = bf[0], df[0], bi[0], di[0]
        bf1_fp.append(peak_f1(bf, tb, valid)); df1_fp.append(peak_f1(df, td, valid))
        bf1_i8.append(peak_f1(bi, tb, valid)); df1_i8.append(peak_f1(di, td, valid))
        bpm_f, _ = bpm_of(bf[:valid]); bpm_i, _ = bpm_of(bi[:valid])
        if bpm_f is not None and bpm_i is not None:
            n_bpm += 1
            if abs(bpm_f - bpm_i) <= 0.6: n_bpm_ok += 1
            grid_drops.append(1.0 - peaks_agree(pick_peaks(bf[:valid]), pick_peaks(bi[:valid])))

    groove_lines = []
    for bpm in (95.0, 110.0, 120.0, 128.0, 140.0):
        ch, v = chunkify(app_mel(synth_groove(bpm, 24.0)))
        bo, do = s_i8.run(None, {"input_spectrogram": ch[None]})
        bo, do = bo[0, :v], do[0, :v]
        pb, nb = bpm_of(bo); nd = len(pick_peaks(do))
        groove_lines.append(f"| {bpm:5.1f} | {str(pb):5s} | {nb:2d} | {nd:2d} | {bo.max():+5.2f} | {do.max():+5.2f} |")

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    summary_md = (
        f"## BeatTCN v2 (`beattcn_int8.onnx`)\n\n"
        f"- **File:** `beattcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`)\n"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (1500 frames):** `{ms2:.1f} ms` (2t) / `{ms1:.1f} ms` (1t)\n"
        f"- **Val FP32 vs Teacher ({args.teacher}):** Beat F1 = `{np.mean(bf1_fp):.3f}`, Downbeat F1 = `{np.mean(df1_fp):.3f}`\n"
        f"- **Val INT8 vs Teacher ({args.teacher}):** Beat F1 = `{np.mean(bf1_i8):.3f}`, Downbeat F1 = `{np.mean(df1_i8):.3f}`\n"
        f"- **FP32 vs INT8 BPM match (±0.6):** `{n_bpm_ok}/{n_bpm}` (grid drop: `{np.mean(grid_drops)*100 if grid_drops else 0:.2f}%`)\n"
        f"- **Dataset & Training:** train `{len(train_items)}`, val `{len(val_items)}`, epochs `{ep_done}/{args.epochs}`, total `{(time.time()-t_global)/60:.1f} min`\n\n"
        f"### Synthetic 4/4 Groove Check (24s)\n"
        f"| True BPM | Pred BPM | Beats | Downbeats | max(beat) | max(downbeat) |\n|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(groove_lines) + "\n"
    )
    with open(os.path.join(args.out_dir, "beattcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)

if __name__ == "__main__":
    main()
