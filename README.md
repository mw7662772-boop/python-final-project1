# NumPy OpenCLIP — Fine-Tuned ViT-B/32 Image–Text Retrieval

A complete, from-scratch NumPy implementation of a fine-tuned OpenCLIP ViT-B/32 model. It encodes images and text into a shared 512-dimensional space, computes the symmetric CLIP contrastive loss, and ranks gallery candidates for text→image and image→text retrieval. Only NumPy (math) and Pillow (image I/O) are needed at runtime; the BPE tokenizer, encoders, loss and retrieval code use elementary NumPy plus the Python standard library — no PyTorch, `open_clip`, SciPy, regex or ftfy.

## Quick start

```bash
git clone https://github.com/mw7662772-boop/python-final-project1.git
cd python-final-project1
python -m pip install -r requirements.txt
python fetch_weights.py      # downloads openclip.npz (~585 MiB) and verifies its SHA-256
python test.py --check
```

`fetch_weights.py` stores the checkpoint as `./openclip.npz` and checks both its byte size and SHA-256. A successful `--check` ends with:

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS ...
...
I2T-05 PASS ...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

## Usage

| Command | What it does |
| --- | --- |
| `python test.py` / `python test.py --interactive` | continuous prompt: type text or paste an image path, `q` exits |
| `python test.py --text "a person riding a bicycle"` | print the best matching image path |
| `python test.py --image path/to/photo.jpg` | print the best matching caption and headline |
| `python test.py --check` | reference token/embedding/loss checks plus five text→image and five image→text cases |
| `python test.py --text "..." --output results` | export the retrieved image, caption and `results.json` |
| `python test.py --weights PATH` | use a checkpoint outside the repository (or set `OPENCLIP_WEIGHTS`) |

The demo gallery contains ten curated pairs; `test.py` loads the model and the gallery once per run.

## Repository layout

| Path | Purpose |
| --- | --- |
| `clip.py` | checkpoint loading, cosine similarity matrix, symmetric CLIP loss, stable ranking |
| `image_encoder.py` | 32×32 patch embedding (49 patches), 12-layer width-768 / 12-head Transformer, CLS pooling, projection and L2 normalization |
| `text_encoder.py` | token/position embeddings, 12-layer width-512 / 8-head causal Transformer, EOT pooling, projection and L2 normalization |
| `preprocess_image.py` | shortest-edge bicubic resize, 224 center crop, OpenCLIP normalization, NCHW layout |
| `preprocess_text.py` | original 49,408-token byte-level BPE, caption + headline, SOT/EOT, padding/truncation to 77 tokens |
| `test.py` | CLI, reference checks, retrieval, interactive mode and export |
| `fetch_weights.py` | downloads `openclip.npz` from the GitHub Release and verifies size and SHA-256 |
| `demo_data/` | ten demo images, `cases.json`, teacher reference `reference.npz`, `rebuild.py` |
| `data.csv` | 20,000 source records (article id, headline, caption, URLs, image path, SHA-256) |
| `requirements.txt` | `numpy>=1.24`, `Pillow>=9.1` |

## Data and checkpoint

| Asset | Size | Availability |
| --- | --- | --- |
| `openclip.npz` | 585 MiB (613,030,292 bytes) | GitHub Release `v1.0` asset, fetched by `fetch_weights.py`; SHA-256 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd` |
| `demo_data/` | 484 KiB | committed to this repository |
| `data.csv` | 23 MiB | committed to this repository |
| 20,000 source images, `datasets/sources.csv`, teacher `gallery.npz` | — | not distributed; needed only for `--full-gallery` |

The checkpoint holds the single fine-tuned 151,277,313-parameter FP32 ViT-B/32 model plus the original BPE merges; no model configuration or pretrained-model selection is required. `demo_data/reference.npz` is an independent FP32 reference from the teacher PyTorch model. `demo_data/README.md` documents the selection and how to verify or rebuild the demo files against `data.csv`:

```bash
python demo_data/rebuild.py --verify-only
```

## Implementation notes

- **Shapes.** Inputs are `[B,3,224,224]` images and `[B,77]` token IDs; both towers return unit-length `[B,512]`. Visual tower: 12 layers, width 768, 12 heads, MLP 3072. Text tower: 12 layers, width 512, 8 heads, MLP 2048. Head dimension is 64.
- **Weight orientation.** Linear weights are `[out,in]` and are multiplied as `x @ W.T`; the final `visual.proj` and `text_projection` are `[in,out]` and are not transposed.
- **Attention.** Text layers use `causal=True` with no padding-key mask, matching the real checkpoint; a query at position `i` can only attend to keys `0..i`, so PAD tokens after EOT never affect the pooled vector.
- **EOT pooling.** The first `EOT=49407` token is located per sample. `PreprocessText.encode` always appends EOT and keeps it at position 76 when the text is truncated to 77 tokens. `TextEncoder.__call__` validates the `[B,77]` shape and raises a `ValueError` naming the sample if EOT is missing, instead of indexing out of range.
- **Exact GELU.** OpenCLIP's exact `0.5*x*(1+erf(x/sqrt(2)))` is kept. Because `math.erf` is scalar, the flattened tensor is converted once to float64 Python floats, pre-divided by `sqrt(2)` and evaluated with `map`/`np.fromiter`; results are bit-identical to the element-by-element loop and about 2.5× faster. The erf evaluation remains the main CPU hotspot.
- **Metadata decoding.** `parse_metadata` accepts the checkpoint metadata stored as a Unicode scalar, `bytes`, a 0-d array or a memoryview, so a re-saved checkpoint with byte metadata still loads.
- **Missing assets.** A missing `openclip.npz` raises a `FileNotFoundError` telling you to run `fetch_weights.py` (or pass `--weights` / set `OPENCLIP_WEIGHTS`). Missing demo files point to `git checkout -- demo_data` or `demo_data/rebuild.py`.
- **Ranking.** `CLIP.rank` uses Python's stable sort on descending scores, so ties keep the original gallery order.

## Optional: full 20,000-candidate gallery

`--full-gallery` searches the full dataset instead of the ten-image demo gallery. It depends on teacher artifacts that are **not** part of this repository and expects them next to the repository root:

```text
../datasets/sources.csv                 # 20,000 caption/headline/image_path rows
../datasets/raw/images/...              # the 20,000 images
../openclip_teacher/runs/current/gallery.npz   # image_embeddings [20000,512], text_embeddings [20000,512]
```

Run it as:

```bash
python test.py --full-gallery --text "a person riding a bicycle"
```

When these files are absent, `test.py` exits immediately with a message listing the missing paths, and the default demo flow keeps working. Because the full-gallery features come from the teacher model, their accuracy is the teacher model's; the demo flow is the part this repository verifies end to end.

## Requirements and performance

- Python 3.9+ (tested with 3.13), `numpy>=1.24` (tested with 2.5.5), `Pillow>=9.1` (tested with 13.0.0; needed for `Image.Resampling.BICUBIC`).
- On a desktop CPU with `OPENBLAS_NUM_THREADS=4`: roughly 1.4 s per image and 1.0 s per text; `python test.py --check` (model load + ten images + ten texts + checks) takes about 11 s.
- Only `numpy`, `Pillow` and the standard library are imported; there is no GPU or deep-learning framework code path.

## Provenance

`data.csv` records 20,000 N24News / The New York Times article metadata rows (headlines, captions, source URLs, image paths and SHA-256 hashes). The ten demo pairs are a subset of those rows and are curated successes of the fine-tuned model, not a dataset accuracy estimate. The model is a fine-tuned OpenCLIP ViT-B/32 checkpoint.
