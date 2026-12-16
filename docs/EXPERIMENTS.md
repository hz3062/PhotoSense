# Reproducing the PhotoSense experiments

For normal use, follow the [quick start](../README.md#quick-start). The app loads the small trained models from [weights/](../weights/) and fetches the two pretrained feature extractors on first use. The steps below are optional.

## Check the installation

From the directory that contains `app.py`, activate the Python environment created during setup. On macOS or Linux, run `source .venv/bin/activate`. In Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`.

```bash
python -m unittest -v
```

The six tests cover scoring, split membership, unchanged control images, image orientation and repeatability, invalid inputs, and original file preservation during ZIP export.

## Run both experiments

Run these commands in order from the same directory. Use a fresh `run/` directory for each experiment if you want to preserve earlier outputs. The scripts write into `cache/` and `run/` and leave the reference files in `weights/` unchanged.

```bash
python resources.py --train
python fetch_koniq.py --count 2250
python train.py
python evaluate_real.py --weights run/fusion.pt
python calibrate.py --weights run/fusion.pt
python diagnostics.py --folder run
python app.py --weights run/fusion.pt --open-browser
```

The first two commands download and verify the public resources. For a checksum error, check whether the provider has changed the archive or file version before changing any digest. After calibration, the app automatically looks for `opinion.pt` in the same directory as the selected quality checkpoint. Numerical results can differ across hardware and package versions.

### Synthetic defects

[BSDS500 split manifest](../weights/manifest.csv) · [Training curves](../weights/history.csv) · [Test predictions](../weights/predictions.csv) · [Metrics](../weights/metrics.json)

The BSDS500 source images stay in their original splits. A round produces one control, six single-defect views and two views with paired defects. The generator adds effects after resizing. An unmodified control can still have defects from the original photograph.

| Split | Originals | Rounds per original | Views |
| --- | ---: | ---: | ---: |
| Training | 200 | 3 | 5,400 |
| Validation | 100 | 1 | 900 |
| Test | 200 | 1 | 1,800 |

Both regressors use 128 and 64 hidden units and six sigmoid outputs. The baseline takes 37 image measurements. The second model adds 384 frozen ResNet18 features. Training uses seed 4995, AdamW with learning rate 0.002, batches of 128, and 50 epochs. The loss weights squared errors on injected defects four times as heavily as errors on zero targets. The checkpoint with the lowest validation loss is retained for each model.

The dominant-issue metric compares the largest predicted severity with the injected issue on 1,200 single-defect test views. The positive mean absolute error covers injected components of both single and paired defects. These tests measure agreement with the simulator. Real camera defects and human preferences can differ.

Run `python export_views.py --limit 1` to inspect the generated views and labels for the first original under `run/views/`.

### Human ratings

[Pilot scores](../weights/real_metrics.json) · [Rating split](../weights/calibration_split.csv) · [Test predictions](../weights/rating_test.csv) · [Metrics](../weights/calibration.json)

The downloader selects the first 2,250 rated 512 × 384 JPEGs in archive order. The first 250 form a separate pilot for comparing uniform and subject-weighted technical scores. The next 1,500 are for fitting, the following 250 for validation, and the final 250 for testing. This is a custom subset. Archive ordering can introduce selection bias, so the results should not be compared directly with published full-dataset benchmarks.

A ridge regression model estimates the mean opinion score on a 1–5 scale from 421 quality features and 512 CLIP features. Validation mean squared error selected a regularization parameter of 500 from 10, 100, 500, 2,000 and 10,000. The test metrics include Spearman rank correlation and mean absolute error. The threshold table describes the tradeoff between the number of retained images and their average human rating.

## Explore with Jupyter

```bash
python -m pip install jupyterlab
python -m jupyterlab Explore.ipynb
```

The [notebook](../Explore.ipynb) defaults to Berkeley validation images, uses a demonstration cutoff of 70, and leaves retraining disabled. The web app defaults to 75. Before sharing a modified notebook, clear outputs that contain private photos or local paths.

## Sources and dependencies

1. [Berkeley BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) supplies natural images repurposed for degradation synthesis. P. Arbeláez, M. Maire, C. Fowlkes and J. Malik, “Contour Detection and Hierarchical Image Segmentation,” TPAMI, 2011. Segmentation labels are unused.
2. [KonIQ-10k](https://database.mmsp-kn.de/koniq-10k-database.html) supplies mean human ratings. V. Hosu, H. Lin, T. Sziranyi and D. Saupe, [“KonIQ-10k”](https://doi.org/10.1109/TIP.2020.2967829), TIP, 2020. The code uses the [IQA-PyTorch data mirror](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets).
3. [ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) uses torchvision ImageNet weights. K. He et al., [“Deep Residual Learning for Image Recognition”](https://arxiv.org/abs/1512.03385), CVPR, 2016.
4. [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) is loaded via Hugging Face Transformers. A. Radford et al., [“Learning Transferable Visual Models From Natural Language Supervision”](https://proceedings.mlr.press/v139/radford21a.html), ICML, 2021.

See the [CLIP license](../notices/CLIP-LICENSE.txt), [torchvision license](../notices/torchvision-LICENSE.txt), and [runtime dependencies](../requirements.txt). Review the terms at the original sources before redistributing any third-party content.
