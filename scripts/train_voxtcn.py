#!/usr/bin/env python3
"""KittyTune VoxTCN v2 (Depthwise-Separable TCN + BN-fold + dynamic T).
Drop-in MIT replacement for Syvenu: mel [1, T, 128] -> presence [1, T].
"""
import argparse, copy, glob, hashlib, inspect, math, os, shutil, subprocess, time, zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, onnx, onnxruntime as ort, pandas as pd, soundfile as sf, soxr, torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from sklearn.metrics import roc_auc_score

SR, N_FFT, HOP, N_MELS, FPS, CHUNK = 22050, 1024, 441, 128, 50.0, 1500
T_FFT, T_HOP, T_FRAMES = 4096, 1024, 476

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
    seg = min(len(mono44), 485100)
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
    return np.array([share[int(f * fps_stft / 10):max(int(f * fps_stft / 10) + 1, int((f + 1) * fps_stft / 10))].mean()
                     for f in range(steps)], np.float32)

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
                if not member.endswith(".mp3"): continue
                base = os.path.basename(member)
                try: tid = int(base[:-4])
                except ValueError: continue
                if tid in keep:
                    with zf.open(member) as sf_, open(os.path.join(mp3_dir, base), "wb") as df_:
                        shutil.copyfileobj(sf_, df_)
                    extracted += 1
                    if extracted >= max_tracks: break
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

class VoxTCN(torch.nn.Module):
    def __init__(self, width=192, drop=0.1):
        super().__init__()
        self.stem_c = torch.nn.Conv1d(N_MELS, width, 1, bias=False)
        self.stem_n = torch.nn.BatchNorm1d(width)
        self.blocks = torch.nn.ModuleList([DSBlock(width, d, drop) for d in (1, 2, 4, 8, 16, 32, 64, 128)])
        self.head = torch.nn.Conv1d(width, 1, 1)
    def forward(self, x):
        h = torch.relu(self.stem_n(self.stem_c(x.transpose(1, 2))))
        for b in self.blocks: h = b(h)
        return self.head(h).transpose(1, 2)
    def fuse_for_export(self):
        m = copy.deepcopy(self).cpu().eval()
        m.stem_c = torch.nn.utils.fuse_conv_bn_eval(m.stem_c, m.stem_n); m.stem_n = torch.nn.Identity()
        for b in m.blocks: b.fuse()
        return m

class VoxExport(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, mel):
        return torch.sigmoid(self.net(mel))[:, :, 0]

class InMemVoxSet(torch.utils.data.Dataset):
    def __init__(self, items, train=True):
        self.items, self.train = items, train
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        mel_h, tgt, valid, _ = self.items[i]
        mel = mel_h.astype(np.float32).copy()
        if self.train:
            mel[:valid] = np.clip(mel[:valid] * float(np.random.uniform(0.92, 1.08)) + float(np.random.uniform(-0.10, 0.10)), 0.0, None)
            mel[:valid] += np.random.randn(valid, N_MELS).astype(np.float32) * 0.015
        return torch.from_numpy(mel), torch.from_numpy(tgt.astype(np.float32))

def masked_bce(pred, tgt):
    m = tgt >= 0
    if m.sum() == 0: return None
    return torch.nn.functional.binary_cross_entropy_with_logits(pred.squeeze(-1)[m], tgt[m])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/kt_vox")
    ap.add_argument("--out-dir", default="out_voxtcn")
    ap.add_argument("--max-tracks", type=int, default=1005)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=290.0)
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    os.makedirs(args.work_dir, exist_ok=True); os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== VoxTCN v2 | device={device} | cpus={os.cpu_count()} | free={shutil.disk_usage(args.work_dir).free/1e9:.1f} GB ===", flush=True)

    files = prepare_fma_clean(args.work_dir, args.max_tracks)
    scnet_path = os.path.join(args.work_dir, "scnet.int8.onnx")
    if not os.path.exists(scnet_path):
        print("[2/5] Downloading SCNet teacher (MIT)...", flush=True)
        download_file("https://huggingface.co/sneoww98/KittyTune-AutoMix/resolve/main/scnet.int8.onnx", scnet_path)

    so_sc = ort.SessionOptions()
    so_sc.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4)); so_sc.inter_op_num_threads = 1
    sess = ort.InferenceSession(scnet_path, so_sc, providers=["CPUExecutionProvider"])
    print(f"[2/5] Labeling {len(files)} clips with SCNet ({so_sc.intra_op_num_threads}t)...", flush=True)

    seg_samp = 485100
    real_items, clean_beds, t0, n_skip = [], [], time.time(), 0
    for idx_f, f in enumerate(files):
        if (time.time() - t_global) / 60.0 > args.max_minutes * 0.45 and len(real_items) >= 350:
            print(f"Teacher time cap reached at {len(real_items)} clips.", flush=True); break
        try:
            x44 = load44(f)
            zone = min(len(x44), 30 * 44100)
            if zone < 44100 * 12: n_skip += 1; continue
            mid = (zone - seg_samp) // 2 if zone >= seg_samp else 0
            seg = x44[mid:mid + seg_samp]
            share = vocal_share(seg, sess)
            mel_full = app_mel(soxr.resample(x44[:zone], 44100, SR))
            take = min(mel_full.shape[0], CHUNK)
            chunk = np.zeros((CHUNK, N_MELS), np.float32); chunk[:take] = mel_full[:take]
            seg_start_f = int(round(mid / 44100.0 * FPS))
            seg_frames = min(int(round(len(seg) / 44100.0 * FPS)), CHUNK - seg_start_f)
            if seg_frames <= 0: n_skip += 1; continue
            tgt = np.full(CHUNK, -1.0, np.float32)
            tgt[seg_start_f:seg_start_f + seg_frames] = np.interp(np.arange(seg_frames) / FPS, np.arange(share.size) / 10.0, share)
            real_items.append((chunk.astype(np.float16), tgt, int(take), False))
            if len(clean_beds) < 100 and float(share.max()) < 0.2: clean_beds.append(f)
            if len(real_items) % 100 == 0:
                r = (time.time() - t0) / len(real_items)
                print(f"  labeled {len(real_items)}/{len(files)} ({r:.2f} s/clip, ETA {r*(len(files)-idx_f-1)/60:.1f}m)", flush=True)
        except Exception:
            n_skip += 1
    del sess
    print(f"[2/5] SCNet done: {len(real_items)} clips | clean beds: {len(clean_beds)}", flush=True)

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
            if y.ndim > 1: y = y.mean(1)
            voc_clips.append((np.asarray(y, np.float32), s))
        if voc_clips and clean_beds:
            rng = np.random.default_rng(0)
            for k, (y, s) in enumerate(voc_clips):
                y22 = y if s == SR else soxr.resample(y, s, SR)
                for j in range(3):
                    bed22 = soxr.resample(load44(clean_beds[(k * 3 + j) % len(clean_beds)]), 44100, SR)[:int(30 * SR)]
                    if len(bed22) < 12 * SR: continue
                    gain = 0.25 + 0.55 * rng.random()
                    mix_len = min(int(30 * SR), len(y22) + int(10 * SR))
                    start = int(rng.integers(0, max(1, mix_len - len(y22))))
                    mix = np.zeros(mix_len, np.float32); vocmask = np.zeros(mix_len, np.float32)
                    seg = y22[:mix_len - start]
                    mix[start:start + len(seg)] += seg * gain
                    vocmask[start:start + len(seg)] = np.abs(seg * gain)
                    L = min(len(mix), len(bed22))
                    mix[:L] += bed22[:L] * (0.7 / (np.abs(bed22).max() + 1e-9))
                    mel = app_mel(mix / (np.abs(mix).max() + 1e-9) * 0.9)
                    chunk = np.zeros((CHUNK, N_MELS), np.float32); take = min(mel.shape[0], CHUNK); chunk[:take] = mel[:take]
                    fr = min(int((len(vocmask) - N_FFT) // HOP) + 1, CHUNK)
                    rms = np.sqrt(np.array([np.mean(vocmask[i * HOP:i * HOP + N_FFT] ** 2) for i in range(fr)], np.float32) + 1e-12)
                    tgt = np.full(CHUNK, -1.0, np.float32); tgt[:fr] = (rms > 0.02).astype(np.float32)
                    synth_items.append((chunk.astype(np.float16), tgt, int(take), True))
            print(f"[2/5] Added {len(synth_items)} vocadito synthetic mixes", flush=True)
    except Exception as e:
        print(f"[2/5] vocadito skipped: {e}", flush=True)

    shutil.rmtree(os.path.join(args.work_dir, "fma_clean_mp3"), ignore_errors=True)
    shutil.rmtree(os.path.join(args.work_dir, "vocadito"), ignore_errors=True)

    r_perm = np.random.default_rng(0).permutation(len(real_items))
    n_val_r = min(100, max(50, int(len(real_items) * 0.12)))
    val_items = [real_items[i] for i in r_perm[:n_val_r]] + synth_items[:20]
    train_items = [real_items[i] for i in r_perm[n_val_r:]] + synth_items[20:]
    dl_tr = torch.utils.data.DataLoader(InMemVoxSet(train_items, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(InMemVoxSet(val_items, False), batch_size=args.batch_size, num_workers=0)

    student = VoxTCN().to(device)
    print(f"[3/5] Train={len(train_items)} Val={len(val_items)} | params={sum(p.numel() for p in student.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=len(dl_tr) * args.epochs, pct_start=0.15)
    best_pt, best_va, ep_done = os.path.join(args.out_dir, "voxtcn_best.pt"), 1e9, 0
    for ep in range(args.epochs):
        if ep >= 8 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            print("Time budget reached — exporting best checkpoint!", flush=True); break
        t_ep = time.time(); student.train(); tr_l, nb_tr = 0.0, 0
        for mel, tgt in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = masked_bce(student(mel.to(device)), tgt.to(device))
            if loss is None: continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step(); sched.step(); tr_l += loss.item(); nb_tr += 1
        student.eval(); va_l, nb_va = 0.0, 0
        with torch.no_grad():
            for mel, tgt in dl_va:
                loss = masked_bce(student(mel.to(device)), tgt.to(device))
                if loss is None: continue
                va_l += loss.item(); nb_va += 1
        va_l /= max(nb_va, 1); ep_done = ep + 1
        print(f"  ep {ep_done:2d}/{args.epochs} | tr={tr_l/max(nb_tr,1):.4f} va={va_l:.4f} | {time.time()-t_ep:.0f}s", flush=True)
        if va_l < best_va:
            best_va = va_l; torch.save(student.state_dict(), best_pt)

    print("[4/5] Fusing BN & exporting dynamic-T ONNX (FP32 + INT8 QDQ)...", flush=True)
    student.load_state_dict(torch.load(best_pt, map_location="cpu"))
    exp_net = VoxExport(student.fuse_for_export()).cpu().eval()
    fp32_path = os.path.join(args.out_dir, "voxtcn_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "voxtcn_int8.onnx")
    kw = dict(opset_version=17, input_names=["mel"], output_names=["presence"],
              dynamic_axes={"mel": {1: "T"}, "presence": {1: "T"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters: kw["dynamo"] = False
    torch.onnx.export(exp_net, torch.randn(1, 1200, N_MELS), fp32_path, **kw)

    gm = onnx.load(fp32_path)
    convs = [n.name for n in gm.graph.node if n.op_type == "Conv"]
    assert len(convs) >= 2 and not any(n.op_type == "BatchNormalization" for n in gm.graph.node)

    class Calib(CalibrationDataReader):
        def __init__(self, data_items, limit=120): self.data, self.i = data_items[:limit], 0
        def get_next(self):
            if self.i >= len(self.data): return None
            m, _, v, _ = self.data[self.i]; self.i += 1
            return {"mel": m[:min(int(v), 1200)].astype(np.float32)[None]}
        def rewind(self): self.i = 0

    quantize_static(fp32_path, int8_path, Calib(train_items), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=[convs[0], convs[-1]])

    print("[5/5] Evaluating ROC-AUC, parity & speed...", flush=True)
    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2; so2.inter_op_num_threads = 1
    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
    s_fp = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    s_i8 = ort.InferenceSession(int8_path, so2, providers=["CPUExecutionProvider"])
    s_i8_1 = ort.InferenceSession(int8_path, so1, providers=["CPUExecutionProvider"])
    for tl in (1000, 1200):
        assert s_i8.run(None, {"mel": np.zeros((1, tl, N_MELS), np.float32)})[0].shape == (1, tl)

    ln0 = min(val_items[0][2], 1200)
    xq = val_items[0][0][:ln0].astype(np.float32)[None]
    max_dp = float(np.abs(s_fp.run(None, {"mel": xq})[0] - s_i8.run(None, {"mel": xq})[0]).max())

    agree = nfr = 0; ys, ps = [], []
    for mel_h, tgt, valid, _ in val_items:
        ln = min(int(valid), 1200)
        if ln >= 100:
            xq2 = mel_h[:ln].astype(np.float32)[None]
            a, b_ = s_fp.run(None, {"mel": xq2})[0][0], s_i8.run(None, {"mel": xq2})[0][0]
            agree += int(((a >= 0.5) == (b_ >= 0.5)).sum()); nfr += ln
        sel = tgt[:valid] >= 0
        if sel.sum() >= 50:
            p = s_i8.run(None, {"mel": mel_h[:valid].astype(np.float32)[None]})[0][0][:valid]
            ys.append((tgt[:valid] >= 0.5)[sel]); ps.append(p[sel])
    agree_pct = 100.0 * agree / max(nfr, 1)
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    auc, pos_pct = float(roc_auc_score(y_all, p_all)), float(y_all.mean()) * 100.0

    s_i8.run(None, {"mel": xq}); s_i8_1.run(None, {"mel": xq})
    t2, t1 = [], []
    for _ in range(25):
        ts = time.perf_counter(); s_i8.run(None, {"mel": xq}); t2.append(time.perf_counter() - ts)
        ts = time.perf_counter(); s_i8_1.run(None, {"mel": xq}); t1.append(time.perf_counter() - ts)
    ms2, ms1 = float(np.median(t2) * 1000), float(np.median(t1) * 1000)

    mel_h, tgt, v, _ = next(it for it in val_items if not it[3])
    p_plot = s_i8.run(None, {"mel": mel_h[:v].astype(np.float32)[None]})[0][0][:v]
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(v) / FPS, np.where(tgt[:v] >= 0, tgt[:v], np.nan), label="SCNet (teacher)", alpha=0.65)
    plt.plot(np.arange(v) / FPS, p_plot, label="VoxTCN v2 INT8", alpha=0.9)
    plt.xlabel("seconds"); plt.ylim(-0.05, 1.05); plt.legend(); plt.title("Vocal activity curve")
    plt.savefig(os.path.join(args.out_dir, "voxtcn_curve.png"), dpi=120, bbox_inches="tight"); plt.close()

    int8_bytes = os.path.getsize(int8_path)
    int8_sha = hashlib.sha256(open(int8_path, "rb").read()).hexdigest()
    summary_md = (
        f"## VoxTCN v2 (`voxtcn_int8.onnx`)\n\n"
        f"- **File:** `voxtcn_int8.onnx` (`{int8_bytes:,}` bytes / `{int8_bytes/1e6:.2f} MB`, FP32: `{os.path.getsize(fp32_path)/1e6:.2f} MB`)\n"
        f"- **SHA-256:** `{int8_sha}`\n"
        f"- **CPU Speed (~{ln0/FPS:.0f}s):** `{ms2:.1f} ms` (2t) / `{ms1:.1f} ms` (1t)\n"
        f"- **ROC-AUC vs SCNet:** `{auc:.3f}` (positive frames: `{pos_pct:.0f}%`)\n"
        f"- **FP32 vs INT8 parity:** `{agree_pct:.2f}%` frames agree, `max |Δpresence| = {max_dp:.4f}`\n"
        f"- **Dataset & Training:** train `{len(train_items)}`, val `{len(val_items)}`, val loss `{best_va:.4f}`, epochs `{ep_done}/{args.epochs}`, total `{(time.time()-t_global)/60:.1f} min`\n"
    )
    with open(os.path.join(args.out_dir, "voxtcn_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md, flush=True)

if __name__ == "__main__":
    main()
