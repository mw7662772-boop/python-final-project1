# Retrieval demo data

Committed to this repository, so a fresh clone can run `python test.py --check` as soon as `openclip.npz` has been fetched.

| File | Contents |
| --- | --- |
| `cases.json` | ten gallery records (caption + headline, local image path, source URL) and five text-to-image + five image-to-text cases |
| `images/*.jpg` | the ten images, converted to RGB JPEG with the long edge at most 512 px, quality 88 |
| `reference.npz` | independent FP32 reference calculated by the teacher PyTorch model: `tokens` `[10,77]`, `image_embeddings` `[10,512]`, `text_embeddings` `[10,512]` |

The ten pairs are curated successes of the fine-tuned model (`selection` in `cases.json`), not a dataset accuracy estimate. `test.py` recomputes the features with the NumPy encoder and checks them against `reference.npz` with `rtol=5e-4, atol=5e-5`.

## Provenance

All ten records are a subset of the repository's `data.csv` (20,000 rows from N24News / The New York Times metadata). Each image's SHA-256 is recorded there as `image_sha256` and matches the committed JPEG byte for byte.

## Rebuild / verify

`rebuild.py` restores the ten images and rewrites `cases.json` from `data.csv`; `reference.npz` is not regenerated because it comes from the teacher model.

```powershell
python demo_data/rebuild.py --verify-only
python demo_data/rebuild.py                              # re-download missing images from image_url
python demo_data/rebuild.py --source-root "C:\path\to\datasets"
```

The download path needs network access to the original image URLs. If an image cannot be fetched any more, restore the committed copy with `git checkout -- demo_data`.
