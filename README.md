# PhotoSense

PhotoSense checks a single photograph for six quality problems or helps you choose a smaller set from an album. It runs in a browser on your computer. You can correct a subject label, adjust the cutoff, review excluded images and download the selected originals.

| Inspect a photo | Select from an album |
| --- | --- |
| [![Single-photo analysis with an architecture prediction and score](screenshots/single.png)](screenshots/single.png) | [![Batch selection with a score cutoff and a ZIP download](screenshots/batch.png)](screenshots/batch.png) |

**Project credits**  
Haoxuan Zhong proposed subject-aware feedback and the two modes, and supplied examples from local testing. OpenAI’s ChatGPT/Codex generated the reference implementation and documentation, ran the training and evaluation scripts, and produced the included checkpoints and metrics. This repository is an AI-authored reference for study.

## Quick start

Use Python 3.11 or 3.12. The app works on CPU. The first launch needs internet access for dependencies and about 625 MiB of pretrained weights. The small fitted models are already in [weights/](weights/). You can use both modes without downloading a training dataset or running training.

### Apple Silicon Mac or x86-64 Linux

Open a terminal in the directory containing this README and run the launcher.

```bash
bash start.command
```

The launcher creates a virtual environment, installs dependencies and opens the browser after the server responds. Keep the terminal open. To stop the app, press **Control-C**. For repeat visits, run the same command.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open-browser
```

### Manual setup on macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --open-browser
```

On CPU-only x86-64 Linux, the launcher installs the CPU PyTorch wheels to reduce download size. The pinned PyTorch version needs native Apple Silicon Python on macOS. This project was tested on Linux with Python 3.12 and CPU PyTorch.

## Using the app

1. **Single photo** displays the predicted subject, overall score, technical score, estimated human rating and six severity bars. The subject dropdown lets you correct a mismatch. Choose **Other** for a subject outside the seven automatic categories.
2. **Batch selection** sorts images by score. The default minimum is 75, inclusive. Lower it to retain more photos. Select subject categories and optionally limit the number kept. Click any tile to see details. Ties preserve the upload order.
3. **Export** downloads selected originals in a ZIP with numbered filenames. The CSV contains scores, decisions, predicted issues and skipped-file reasons. Check **Excluded** before making a final choice.

The app accepts JPEG, PNG and WebP. Each file can be up to 25 MiB and 52 megapixels. A batch can contain up to 100 files totaling 250 MiB. Export HEIC or RAW files to JPEG first.

**Privacy.** The app binds to the loopback address. A local server processes the images and may temporarily spool files to disk. Original files stay unchanged, including any GPS metadata in exported photos. Keep private albums, notebook outputs and exports out of public commits.

## How the score works

- [CLIP ViT-B/32](engine.py) compares each photo with seven category prompts. Its relative match describes the available choices. It is not a calibrated probability.
- [The quality model](quality.py) combines 37 image measurements with 384 features from the first two residual stages of a frozen ResNet18. A trained regression head estimates defocus blur, motion blur, underexposure, overexposure, noise and low contrast.
- [A ridge regressor](calibrate.py) uses the same 421 features and 512 CLIP features to estimate the average human rating on a 1–5 scale.
- The technical score penalizes the strongest subject-weighted defect and the average of all six weighted defects. The final score uses 30% technical quality and 70% predicted rating, with both components scaled to 0–100. Correcting the subject changes the technical weighting and advice.

## Reference results

| Evaluation | Baseline | Comparison |
| --- | ---: | ---: |
| Dominant issue on 1,200 synthetic single-defect views | Statistics only 92.92% | Statistics + ResNet18 95.92% |
| Mean absolute error on injected severities, scale 0–1 | Statistics only 0.1137 | Statistics + ResNet18 0.0866 |
| Rank correlation with human ratings, 250 held-out photos | Rating alone 0.800 | Combined score 0.759 |

At a cutoff of 75, the app selected 44 of 250 held-out photographs. Their average human rating was 3.68/5 compared with 3.22/5 across the full sample. The rating model alone gave better rank agreement. The combined score preserves an explicit penalty for technical defects. The 95.92% result concerns synthetic defects only. Subject classification accuracy was not measured.

![Training curves, per-defect errors and a comparison with human ratings](weights/diagnostics.png)

[Experiment instructions](docs/EXPERIMENTS.md) · [Synthetic metrics](weights/metrics.json) · [Human rating metrics](weights/calibration.json) · [Notebook](Explore.ipynb)

## Troubleshooting

- **Connection refused** — wait for “PhotoSense is ready” and use the exact address printed in Terminal. The default is http://127.0.0.1:8765/. The app picks another port if that one is busy. Opening the HTML file directly cannot start the server. Check `startup.log` if the launcher stops.
- **CLIP unavailable** — activate the environment, then run `python app.py --no-clip --open-browser` for general technical scoring. This mode still uses the ResNet18 weights. It skips automatic subjects and the human rating model.
- **Empty shortlist** — lower the cutoff, enable all subjects and remove the top-photo limit. The app can discard every image at a strict threshold.
- **Unexpected labels or scores** — an off-center subject, artistic blur, unusual lighting or a subject missing from the seven prompts can mislead the model. Review important pictures at full resolution.

## Data and credits

See [sources and dependencies](docs/EXPERIMENTS.md#sources-and-dependencies) and [third-party notices](notices/). The screenshots use the [architecture photograph by danielbuechele](https://www.flickr.com/photos/danielbuechele/6061409035/) distributed with scikit-learn under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). PhotoSense displays a resized preview. The training photographs and large pretrained weights are downloaded separately.
