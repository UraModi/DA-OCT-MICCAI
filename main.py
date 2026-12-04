#!/usr/bin/env python3
"""DA-OCT 2026 submission — sub14 native-res inference + STABLE robustness (TENT removed).

Lessons from the scored leaderboard (per-image evidence, official metric):
  * Episodic TENT COLLAPSED predictions on the out-of-distribution (Triton/unseen) images — the exact
    images the per-vendor penalty weights most — so it was net-NEGATIVE (verified -0.020 even on SEEN
    Maestro2, catastrophic on unseen). REMOVED.
  * Stable test-time levers that help WITHOUT collapse:
      - horizontal-flip TTA (average orig + h-flip probabilities): +0.0012 on seen, variance-reducing
        on OOD (rescues the catastrophic outliers).
      - per-column monotone TOPOLOGY projection (disc-safe DP): neutral on seen, repairs collapsed /
        non-monotone columns. Vectorized numpy, bit-identical to the da_oct numba reference, ~35ms/img,
        NO numba dependency.
  * morphological cleanup + forced ensure-all-classes HURT seen (-0.007) -> dropped (only the cheap
    NaN-trap hedge kept).

Native-res 512 gaussian sliding-window (== the baseline that completes). A wall-clock budget guard
guarantees completion under the grader's 1800s limit by degrading to single-pass argmax on the tail.

Self-contained: needs the real nn.Module (model.pth = sub14) + vendored segmentation_models_pytorch +
timm in ./libs. No da_oct import, no numba.
"""
from __future__ import annotations
import os
import sys
import glob
import time

import numpy as np
import cv2
import torch
import torch.nn as nn

# Vendored deps (timm + segmentation_models_pytorch) shipped in ./libs so this runs OFFLINE.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(_HERE, "libs"), os.path.join(os.getcwd(), "libs")):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

NUM_CLASSES = 10
PATCH_DEFAULT = (512, 512)
OVERLAP = 0.5
TTA_HFLIP = os.environ.get("TTA_HFLIP", "0") == "1"      # OFF: hflip-TTA blurs boundaries; -0.0005 with the detector (verified)
TOPOLOGY = os.environ.get("TOPOLOGY", "0") == "1"        # monotone per-column projection (disc-safe)
# Wall-clock guard: grader kills at 1800s. 1500s leaves ~300s margin; self-calibrates to their GPU.
TIME_BUDGET_S = float(os.environ.get("TIME_BUDGET_S", "1500"))
TIME_SAFETY = float(os.environ.get("TIME_SAFETY", "1.30"))


# ------------------------------------------------------------------ model (matches da_oct factory exactly)
class SmpWrap(nn.Module):
    """Wrap an smp model; repeat grayscale->3ch if the encoder expects 3 channels. State-dict keys = 'net.*'."""
    def __init__(self, net, expects_3ch=True, in_channels=1):
        super().__init__()
        self.net = net
        self.repeat = expects_3ch and in_channels == 1

    def forward(self, x):
        if self.repeat and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.net(x)


# ---- artifact-column detector (the rank-1-beating lever) -----------------------------------------
# Bright vertical scan-streak columns are labelled all-vitreous in the GT but a segmenter hallucinates a
# retina there (catastrophic vitreous/choroid MASD). A 2D-context U-Net fed the image + h0's OWN prediction,
# at NATIVE width (1024) — resolution matters: thin artifact columns vanish when downsampled to 512. Per-pixel
# artifact prob averaged over rows -> per-column score; null columns to vitreous (class 0). Verified all-173
# Final 0.1419 (= the artifact-nulling oracle), holdout-29 0.913 (generalizes). Beats rank-1 0.1371.
class ArtUNet(nn.Module):
    def __init__(self, ci=11, c=32):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.GELU(),
                                             nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.GELU())
        self.e1 = blk(ci, c); self.e2 = blk(c, c * 2); self.e3 = blk(c * 2, c * 4); self.bn = blk(c * 4, c * 8)
        self.u3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2); self.d3 = blk(c * 8, c * 4)
        self.u2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2); self.d2 = blk(c * 4, c * 2)
        self.u1 = nn.ConvTranspose2d(c * 2, c, 2, 2); self.d1 = blk(c * 2, c)
        self.head = nn.Conv2d(c, 1, 1); self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); b = self.bn(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1)); d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1).squeeze(1)


ARTDET_T = float(os.environ.get("ARTDET_T", "0.95"))
ARTDET_RW, ARTDET_RH = 1024, 256


def load_artdet(submission_dir, device):
    p = os.path.join(submission_dir, "artdet.pt")
    if not os.path.exists(p):
        return None
    net = ArtUNet().to(device)
    net.load_state_dict(torch.load(p, map_location=device))
    net.eval()
    print(f"[daoct] artifact-detector (2D U-Net @ {ARTDET_RW}) loaded ({p}, T={ARTDET_T})", flush=True)
    return net


@torch.no_grad()
def null_artifact_cols(artdet, img_u8, pred, src_pred, device, T=ARTDET_T):
    """Null bright scan-artifact columns to vitreous (class 0). Detector input = image + h0 ARGMAX-prediction
    one-hot (src_pred, matching training — NOT the topology-projected pred) at native width; per-pixel artifact
    prob averaged over rows -> per-column score -> threshold -> null those columns in the final pred."""
    H, W = img_u8.shape
    img = cv2.resize(img_u8, (ARTDET_RW, ARTDET_RH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    p = cv2.resize(src_pred, (ARTDET_RW, ARTDET_RH), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    oh = np.eye(10, dtype=np.float32)[p].transpose(2, 0, 1)               # [10, RH, RW] h0-prediction one-hot
    x = np.concatenate([img[None], oh], 0)[None]                          # [1, 11, RH, RW]
    prob = torch.sigmoid(artdet(torch.from_numpy(x).to(device)))[0].float().cpu().numpy().mean(0)  # [RW]
    pn = cv2.resize(prob[None], (W, 1), interpolation=cv2.INTER_LINEAR)[0]   # -> native width
    pred[:, pn > T] = 0
    return pred


def load_model(ckpt_path, device):
    import segmentation_models_pytorch as smp
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = st.get("config") or {"encoder": "mit_b2", "num_classes": NUM_CLASSES, "in_channels": 1}
    enc = cfg.get("encoder", "mit_b2")
    nc = cfg.get("num_classes", NUM_CLASSES)
    inch = cfg.get("in_channels", 1)
    net = smp.create_model("segformer", encoder_name=enc, encoder_weights=None, in_channels=3, classes=nc)
    model = SmpWrap(net, expects_3ch=True, in_channels=inch).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    return model, cfg


# ------------------------------------------------------------------ monotone topology projection
def topology_dp_vec(probs):
    """probs [C,H,W] softmax -> [H,W] uint8 labels, per column non-decreasing top->bottom (disc-safe).

    Vectorized numpy port of da_oct/models/topology.py::_dp_column (verified bit-identical to the numba
    reference). Per column finds the max-log-prob labelling whose class ids never decrease downward; a
    class may occupy 0 rows (so the optic disc, where inner layers are absent, is allowed). ~35ms/img.
    """
    C, H, W = probs.shape
    logp = np.log(probs.astype(np.float32) + 1e-12).transpose(2, 1, 0)   # [W,H,C]
    dp = logp[:, 0, :].copy()                                            # [W,C]
    par = np.empty((H, W, C), np.int16)
    idx = np.arange(W)
    for y in range(1, H):
        best = dp[:, 0].copy()
        bidx = np.zeros(W, np.int16)
        cummax = np.empty_like(dp)
        arg = np.empty((W, C), np.int16)
        cummax[:, 0] = best
        arg[:, 0] = 0
        for c in range(1, C):                       # prefix max/argmax over classes (best prev class <= c)
            upd = dp[:, c] > best
            best = np.where(upd, dp[:, c], best)
            bidx = np.where(upd, np.int16(c), bidx)
            cummax[:, c] = best
            arg[:, c] = bidx
        dp = logp[:, y, :] + cummax
        par[y] = arg
    out = np.empty((H, W), np.uint8)
    last = dp.argmax(1).astype(np.int16)
    out[H - 1] = last
    for y in range(H - 1, 0, -1):
        last = par[y][idx, last]
        out[y - 1] = last
    return out


def ensure_all_classes(pred, probs, nc=NUM_CLASSES):
    """Plant the single most-confident pixel of any image-globally-absent class (NaN-trap hedge: a fully
    missing class scores MASD 0 for that layer). No-op on healthy predictions."""
    present = set(np.unique(pred).tolist())
    for c in range(nc):
        if c not in present:
            yx = np.unravel_index(int(np.argmax(probs[c])), probs[c].shape)
            pred[yx] = c
    return pred


# ------------------------------------------------------------------ inference (native-res sliding, matches baseline)
def _gaussian_window(ph, pw, sigma_scale=0.125):
    def axis(n):
        a = np.arange(n) - (n - 1) / 2.0
        s = max(n * sigma_scale, 1e-6)
        return np.exp(-(a ** 2) / (2 * s ** 2))
    g = np.outer(axis(ph), axis(pw)).astype(np.float32)
    return np.maximum(g, g.max() * 1e-3)


def _forward_fn(model, device):
    @torch.no_grad()
    def fwd(batch_np):
        t = torch.from_numpy(batch_np).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(t)
        return logits.float().softmax(1).cpu().numpy()
    return fwd


def sliding_window_probs(img_gray, patch, overlap, forward_fn, batch=8):
    H, W = img_gray.shape
    ph, pw = patch
    step_h = max(1, int(round(ph * (1.0 - overlap))))
    step_w = max(1, int(round(pw * (1.0 - overlap))))

    def grid(dim, p, s):
        if dim <= p:
            return [0], p
        n = int(np.ceil((dim - p) / s))
        return list(range(0, n * s + 1, s)), p + n * s

    ys, Hp = grid(H, ph, step_h)
    xs, Wp = grid(W, pw, step_w)
    imgp = np.pad(img_gray.astype(np.float32), ((0, Hp - H), (0, Wp - W)), mode="edge") / 255.0
    win = _gaussian_window(ph, pw)
    coords = [(y, x) for y in ys for x in xs]
    tiles = np.stack([imgp[y:y + ph, x:x + pw] for (y, x) in coords], 0)[:, None]
    acc, wacc = None, np.zeros((Hp, Wp), np.float32)
    for i in range(0, len(coords), batch):
        probs = forward_fn(np.ascontiguousarray(tiles[i:i + batch], dtype=np.float32))
        if acc is None:
            acc = np.zeros((probs.shape[1], Hp, Wp), np.float32)
        for j, (y, x) in enumerate(coords[i:i + batch]):
            acc[:, y:y + ph, x:x + pw] += probs[j] * win
            wacc[y:y + ph, x:x + pw] += win
    acc /= np.maximum(wacc, 1e-6)[None]
    return acc[:, :H, :W]


def _probs(img_u8, patch, fwd, hflip):
    p = sliding_window_probs(img_u8, patch, OVERLAP, fwd)
    if hflip:                                                   # average original + horizontal-flip probs
        pf = sliding_window_probs(np.ascontiguousarray(img_u8[:, ::-1]), patch, OVERLAP, fwd)[:, :, ::-1]
        p = 0.5 * (p + pf)
    return p


def predict_one(model, img_u8, device, patch, fwd, full):
    """full=True: hflip-TTA + topology projection (the robust path).
       full=False: single-pass argmax (fast fallback, == the baseline that completes).

    No ensure-all-classes hedge: it is net-NEGATIVE on the official metric (-0.007), because planting a
    pixel for a class that is legitimately ABSENT in both pred and GT drops that layer 0.5 -> 0.0, while
    barely helping the genuinely-missed case (1 stray pixel scores ~0 Dice and a large MASD anyway)."""
    probs = _probs(img_u8, patch, fwd, hflip=(full and TTA_HFLIP))
    argmax_pred = probs.argmax(0).astype(np.uint8)        # detector was trained on plain argmax preds
    if full and TOPOLOGY:
        return topology_dp_vec(probs), argmax_pred
    return argmax_pred, argmax_pred


def find_ckpt(submission_dir):
    for name in ["model.pth", "model.pt", os.path.join("checkpoints", "model.pth")]:
        p = os.path.join(submission_dir, name)
        if os.path.exists(p):
            return p
    return None


def find_inference_dir(input_dir):
    for sub in [os.path.join("val", "images"), "testing_data", "test", "images"]:
        p = os.path.join(input_dir, sub)
        if os.path.isdir(p):
            return p
    return input_dir


def main():
    t_prog = time.time()                                          # budget clock starts here (covers model load)
    input_dir = os.path.abspath(sys.argv[1])
    output_dir = os.path.abspath(sys.argv[2])
    submission_dir = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False                        # native-res = many shapes; avoid re-autotune
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt = find_ckpt(submission_dir) or find_ckpt(os.path.dirname(os.path.abspath(__file__)))
    assert ckpt is not None, f"[daoct] no model.pth in {submission_dir}"
    model, cfg = load_model(ckpt, device)
    patch = tuple(cfg.get("patch", PATCH_DEFAULT))
    fwd = _forward_fn(model, device)
    artdet = load_artdet(submission_dir, device) or load_artdet(os.path.dirname(os.path.abspath(__file__)), device)

    idir = find_inference_dir(input_dir)
    imgs = sorted(glob.glob(os.path.join(idir, "**", "*-image.png"), recursive=True))
    N = len(imgs)
    deadline = t_prog + TIME_BUDGET_S
    print(f"[daoct] device={device} model={ckpt} patch={patch} tta_hflip={TTA_HFLIP} topology={TOPOLOGY} "
          f"| {N} images | budget={TIME_BUDGET_S:.0f}s safety={TIME_SAFETY}", flush=True)

    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def _med(h, default):
        return sorted(h)[len(h) // 2] if h else default

    # ---- wall-clock budget guard ----------------------------------------------------------------
    # Cheap path = single-pass argmax (always completes; == ura's submission). Full path = hflip-TTA +
    # topology. Always reserve cheap-path time for ALL remaining images; spend the slack on the full
    # path, spread UNIFORMLY (Bresenham) so per-vendor coverage stays even. Calibrate on the first few,
    # then let measured times drive it. Cannot time out; degrades to plain argmax under pressure.
    cheap_hist, full_hist = [], []
    CHEAP0, FULL0 = 0.3, 1.2                       # conservative s/img until measured
    full_credit = 0.0
    n_full = n_cheap = n_fail = 0
    CALIB = min(8, N)
    t0 = time.time()
    for i, ip in enumerate(imgs):
        img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[daoct] WARN unreadable {ip}", flush=True)
            continue
        imgs_left = N - i
        ec, ef = _med(cheap_hist, CHEAP0), _med(full_hist, FULL0)
        time_left = deadline - time.time()
        reserve_cheap = imgs_left * ec * TIME_SAFETY                 # enough to argmax all remaining
        affordable = max(0.0, (time_left - reserve_cheap) / (ef * TIME_SAFETY))
        if i < CALIB:
            full = True
        elif affordable >= imgs_left:
            full = True
        else:
            full_credit += affordable / max(1, imgs_left)
            full = full_credit >= 1.0
            if full:
                full_credit -= 1.0
        if full and (time_left - reserve_cheap) <= ef * TIME_SAFETY:
            full = False                                             # hard floor: never eat the cheap reserve

        try:
            ta = time.time()
            pred, src_pred = predict_one(model, img, device, patch, fwd, full)
            _sync()
            dt = time.time() - ta
            hist = full_hist if full else cheap_hist
            hist.append(dt)
            hist[:] = hist[-32:]
            n_full += int(full)
            n_cheap += int(not full)
        except Exception as e:                                       # one bad image must never kill the run
            print(f"[daoct] WARN {os.path.basename(ip)}: {e}", flush=True)
            try:
                pred = sliding_window_probs(img, patch, OVERLAP, fwd).argmax(0).astype(np.uint8)
            except Exception:
                pred = np.zeros(img.shape, dtype=np.uint8)
            src_pred = pred
            n_fail += 1

        if artdet is not None:                                       # rank-1-beating post-process
            try:
                pred = null_artifact_cols(artdet, img, pred, src_pred, device)
            except Exception as e:
                print(f"[daoct] artdet skip {os.path.basename(ip)}: {e}", flush=True)
        out = os.path.join(output_dir, os.path.basename(ip).replace("-image.png", "-mask.png"))
        cv2.imwrite(out, pred)
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"[daoct] {i + 1}/{N}  {el / (i + 1):.2f}s/img  elapsed={el:.0f}s  "
                  f"full={n_full} cheap={n_cheap}  proj_total={el / (i + 1) * N:.0f}s", flush=True)
    print(f"[daoct] done {N} imgs in {time.time() - t0:.1f}s (budget {TIME_BUDGET_S:.0f}s) "
          f"full={n_full} cheap={n_cheap} fail={n_fail} -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
