# DA-OCT MICCAI 2026 — Cross-Vendor Retinal OCT Layer Segmentation

Inference code for the submission to the **MICCAI 2026 DA-OCT Challenge** (domain-adaptive
10-class retinal OCT layer segmentation across four vendors) and the accompanying TVST
software paper. The method transfers across Topcon Maestro2, Heidelberg Spectralis, Zeiss
Cirrus and the unseen Topcon Triton given labels for a single acquisition protocol.

Released under the **BSD 2-Clause License** (see `LICENSE`).

## Method (summary)

- **Segmentation backbone:** SegFormer (MiT encoder) wrapped for 1->3-channel grayscale OCT,
  run at native resolution with a Gaussian-weighted 512x512 sliding window.
- **Disc-safe topology projection:** optional per-column monotone (non-decreasing) label
  projection via dynamic programming, allowing absent inner layers at the optic disc.
- **Artifact-column detector (`artdet.pt`):** a small 2D U-Net fed the image plus the
  segmenter's own prediction at native width (1024), which nulls bright vertical scan-streak
  columns to vitreous — the layers are hallucinated there otherwise.
- **Wall-clock budget guard:** self-calibrating scheduler that guarantees completion under the
  grader's 1800 s limit by degrading from the full (TTA + topology) path to single-pass argmax
  on the tail of the queue.

See the TVST paper for the full method, ablations and results.

## Repository layout

```
main.py            Inference entry point (SegFormer + artifact detector + topology)
entrypoint.sh      Challenge wrapper: calls main.py with (input_dir, output_dir, submission_dir)
artdet.pt          Artifact-column detector weights (2D U-Net, ~7.5 MB)
libs/              Vendored dependencies (segmentation_models_pytorch + timm) for offline use
requirements.txt   torch, numpy, opencv (timm/smp are vendored)
model.pth          Segmentation checkpoint (328 MB) — NOT in git, see "Model checkpoint" below
```

## Model checkpoint

`model.pth` (328 MB, the segmentation weights) exceeds GitHub's 100 MB per-file limit and is
therefore **not** stored in git. It is published as a GitHub Release asset. Download it and
place it in the repository root next to `main.py`:

GitHub's release uploader does not accept a bare `.pth`, so the checkpoint is published as a
**ZIP** (`model.pth.zip`). Download it, unzip, and place `model.pth` in the repository root.

- **Download (zip):** https://github.com/UraModi/DA-OCT-MICCAI/releases/download/v1.0/model.pth.zip
- **Unzipped file:** `model.pth`, 328,220,949 bytes
- **SHA-256 (of `model.pth`):** `811e16fbbbf8c5821d8be1981185ef08e106e8b12b91178b84d3552253de3669`

```bash
# from the repository root
curl -L -o model.pth.zip \
  https://github.com/UraModi/DA-OCT-MICCAI/releases/download/v1.0/model.pth.zip
unzip model.pth.zip        # -> model.pth
sha256sum model.pth        # must match the SHA-256 above
```

> The download link becomes live once the `v1.0` release has `model.pth.zip` attached
> (see `RELEASE_UPLOAD.md`).

## Requirements

```
pip install -r requirements.txt
```

`timm` and `segmentation_models_pytorch` are vendored under `libs/`, so they are importable
without installation (the entry point prepends `libs/` to `sys.path`). A CUDA GPU is used when
available; the code falls back to CPU.

## Usage

Direct:

```bash
python main.py <input_dir> <output_dir> <submission_dir>
```

- `<input_dir>` contains the input B-scans as `*-image.png` (searched recursively).
- `<output_dir>` receives one `*-mask.png` per input (single-channel class map, values 0–9).
- `<submission_dir>` is the folder holding `model.pth` and `artdet.pt` (defaults to the script dir).

Or via the challenge wrapper:

```bash
./entrypoint.sh <input_dir> <output_dir> <submission_dir>
```

Optional environment toggles: `TOPOLOGY=1` (monotone projection), `TTA_HFLIP=1`
(horizontal-flip TTA), `TIME_BUDGET_S` (default 1500).

## Citation

If you use this code, please cite the TVST software paper (MICCAI 2026 DA-OCT Challenge Group).

Authors: Ura Modi, Mehul S. Raval — School of Engineering and Applied Science,
Ahmedabad University, Ahmedabad, India.
