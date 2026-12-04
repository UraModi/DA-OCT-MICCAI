# How to publish the model checkpoint (`model.pth`, 328 MB)

The checkpoint is too large for a normal git commit (GitHub's limit is 100 MB per file), so it
is distributed as a **GitHub Release asset**. GitHub's uploader rejects a bare `.pth`, so upload
the **zipped** checkpoint `model.pth.zip`. The README already points at the exact download URL
below, so **no further edits are needed** — just create the release with this tag and asset name.

- **Tag:** `v1.0`
- **Asset filename:** `model.pth.zip` (keep this exact name)
- **Resulting URL (already in the README):**
  `https://github.com/UraModi/DA-OCT-MICCAI/releases/download/v1.0/model.pth.zip`
- **File to upload:** `model.pth.zip` in this folder (contains `model.pth`;
  unzipped SHA-256 `811e16fbbbf8c5821d8be1981185ef08e106e8b12b91178b84d3552253de3669`)

## Option A — GitHub web UI (no tools needed)

1. Go to https://github.com/UraModi/DA-OCT-MICCAI/releases/new
2. **Choose a tag** -> type `v1.0` -> "Create new tag: v1.0 on publish".
3. Release title: `v1.0 - DA-OCT MICCAI 2026 checkpoint`.
4. Drag **`model.pth.zip`** (from this folder) into the "Attach binaries" box and **wait for the
   upload progress bar to reach 100%** before saving (GitHub allows up to 2 GB per asset).
5. Click **Publish release**.
6. Verify the link resolves:
   `https://github.com/UraModi/DA-OCT-MICCAI/releases/download/v1.0/model.pth`

That's it — the README download command and checksum will now work for anyone.

## Option B — GitHub CLI (if you install `gh`)

```bash
# one-time: winget install --id GitHub.cli   (then: gh auth login)
cd /d/da-oct/DA-OCT-MICCAI
gh release create v1.0 model.pth.zip \
  --title "v1.0 - DA-OCT MICCAI 2026 checkpoint" \
  --notes "Segmentation checkpoint (model.pth, 328 MB, zipped) for the DA-OCT MICCAI 2026 submission."
```

## Option C — Zenodo (citable DOI, good for the paper)

Use this if you want a DOI to cite in TVST instead of (or in addition to) the GitHub Release.

1. Sign in at https://zenodo.org (you can log in with GitHub).
2. **New upload** -> drag in `model.pth`.
3. Fill metadata: Title `DA-OCT MICCAI 2026 segmentation checkpoint`; Authors `Modi, Ura; Raval,
   Mehul S.`; License `BSD 2-Clause`; Related identifier -> the GitHub repo URL.
4. **Publish** -> Zenodo issues a DOI.
5. Send me the DOI and I will add it to the README and the manuscript.

---
**Note:** `model.pth` sits in this folder for easy drag-drop but is listed in `.gitignore`, so it
will never be committed to the repository by accident.
