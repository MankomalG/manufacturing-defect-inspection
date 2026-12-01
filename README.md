# Defect Inspection for Manufacturing Quality Control

SEA710 Computer Vision, Group 2, Seneca Polytechnic.

We compare two ways of finding defects in images of manufactured surfaces:

- **Supervised detection (YOLOv8n)**: learns from images where defects are labelled with boxes.
- **Anomaly detection (PatchCore, via Anomalib)**: learns from defect-free images only.

## What we did

1. **YOLOv8n on NEU-DET** (steel surface defects, 6 classes): baseline with 3 seeds, pretrained vs. from scratch, YOLOv8n vs. YOLOv8s, and training with 10/25/50% of the labels.
2. **Head-to-head on two MVTec AD categories (tile and screw)**: both methods are scored on the same test images, with the same split, using image-level AUROC.
3. **Label cost**: YOLO with fewer labelled defect images vs. PatchCore with fewer good images, on both categories.

## Main results

| Experiment | Result |
|---|---|
| YOLOv8n on NEU-DET (180 test images, 3 seeds) | mAP50 0.731 ± 0.005 |
| Tile, image AUROC, 3 random splits: YOLOv8n | 1.000 / 0.993 / 1.000 (mean 0.998 ± 0.004) |
| Tile, image AUROC, 3 random splits: PatchCore | 1.000 / 1.000 / 1.000 |
| Tile, speed on a T4 GPU (batch 1) | YOLOv8n 12.7 ms/image, PatchCore 38.3 ms/image |
| Tile, fewer labels: YOLO with 5 / 11 / 25 / 50 defect images | AUROC 0.631 / 0.980 / 0.998 / 1.000 |
| Tile, fewer good images: PatchCore with 23 / 58 / 115 / 230 | AUROC 1.000 in all cases |
| Screw, image AUROC, 3 random splits: YOLOv8n | 0.963 / 0.885 / 0.948 (mean 0.932 ± 0.041) |
| Screw, image AUROC, 3 random splits: PatchCore | 0.963 / 0.952 / 0.955 (mean 0.957 ± 0.006) |
| Screw, speed on a T4 GPU (batch 1) | YOLOv8n 9.4 ms/image, PatchCore 53.8 ms/image |
| Screw, fewer labels: YOLO with 6 / 18 / 34 / 69 defect images | AUROC 0.793 / 0.838 / 0.855 / 0.963 |
| Screw, fewer good images: PatchCore with 32 / 80 / 160 / 320 | AUROC 0.727 / 0.887 / 0.964 / 0.961 |

**Tile:** both methods are close to perfect, so AUROC cannot separate them. The difference is **label cost**: YOLO needed labelled defects, PatchCore needed none.

**Screw** (small defects on a rotated object) is harder and no longer saturated. PatchCore is steadier across splits, but its lead is smaller than YOLO's spread across splits, so we do not claim that either method wins. Both need more data on screw than on tile.

Caveats: small test sets (tile: 17 defective + 33 good images; screw: 25 defective + 41 good images per split), single training runs, and PatchCore's three split results are not independent (it was fitted once).

## Repository layout

```
yolo/          YOLO notebooks (NEU-DET and tile), prepare_neu_yolo.py, utils.py
patchcore/     PatchCore notebook (tile) and the combined YOLO + PatchCore notebook (screw)
comparison/    compare.py: image AUROC of YOLO vs. PatchCore on the same split
results/       result tables (.csv/.json) and figures
```

## Data (not included)

The datasets are not in this repository. Download them yourself and put them here (the notebooks use these Google Drive paths):

```
MyDrive/SEA700/
├── Data/
│   ├── archive/NEU-DET/                      NEU-DET steel defects (Kaggle copy)
│   └── AnamolyDetectionSet/
│       ├── tile/tile/                        MVTec AD, tile category (train/, test/, ground_truth/)
│       └── screw/screw/                      MVTec AD, screw category (train/, test/, ground_truth/)
└── Project/                                  <- this repository
```

The folder is spelled `AnamolyDetectionSet` in our Drive, and the paths in `yolo/utils.py` and the screw notebook use that spelling. If you use another folder name, change the constants at the top of `yolo/utils.py` and of the screw notebook.

## How to run

All notebooks were run in **Google Colab** with a **T4 GPU**.

1. Put this repository at `MyDrive/SEA700/Project` and open a notebook in Colab.
2. **Tile and NEU-DET notebooks:** run the cells **in order, from the top**. Do **not** use "Run all": some cells train models, overwrite saved results in `results/`, or take a long time.
3. **Screw notebook:** designed to be run with **Run all**. Finished YOLO runs are kept on Drive, so after a disconnect you can run all again and it skips finished training.
4. After a Colab restart, `/content` is wiped. Run the setup cells and the data-preparation cells again before the step you want.

| Notebook | What it does |
|---|---|
| `yolo/YOLO_NEU_DET_Training.ipynb` | YOLOv8n on NEU-DET: training, evaluation, pretraining, model size, limited labels |
| `yolo/tile_yolo.ipynb` | YOLOv8n on MVTec tile: split, training, image AUROC, limited labels, 3 splits, timing |
| `patchcore/patchcore_tile.ipynb` | PatchCore on MVTec tile: fit, scoring, heat maps, speed, fewer good images |
| `patchcore/screw_yolo_patchcore.ipynb` | MVTec screw, both methods in one notebook: splits (3 seeds), YOLOv8n, PatchCore, image/pixel AUROC, per-defect-type AUROC, timing, fewer labels, fewer good images. Outputs are saved to `results/` with the prefix `screw_`. |
| `comparison/compare.py` | Reads the saved scores and prints image AUROC for both methods per split |

Notes:
- The notebooks contain many saved figures and may be slow to open on GitHub.
- The splits are fixed in `results/tile_split_seed42.csv` and `results/screw_split_seed42.csv` (seeds 43 and 44 in the matching files). Both methods are scored on the **test rows** of these files.
- PatchCore was run with Anomalib's default settings. Nothing was tuned on test images.
- On Colab, Anomalib's progress bar can crash the coreset step with a `RecursionError`. The PatchCore notebooks contain the one-line fix.
- Install the packages with `pip install -r requirements.txt` (Colab already has PyTorch).

## Group

Group 2, SEA710 Computer Vision (Seneca Polytechnic).

| Member | Contribution |
|---|---|
| Mankomal Kaur Gandhara | YOLO pipeline (NEU-DET and tile), shared comparison script, PatchCore notebook (`patchcore/patchcore_tile.ipynb`), screw experiments (`patchcore/screw_yolo_patchcore.ipynb`) |
| Arushi Gopinath | [fill in what you actually did] |
| Mia Shajahan | [fill in what you actually did] |

## Credits and licences

- **MVTec AD** (tile and screw categories): Bergmann et al., CVPR 2019. Licensed CC BY-NC-SA 4.0 (non-commercial use). The datasets are not redistributed here. Some figures show a few example images.
- **NEU-DET**: He et al., IEEE Transactions on Instrumentation and Measurement 69(4), 2020 (Kaggle copy).
- **YOLOv8**: Ultralytics, AGPL-3.0.
- **PatchCore**: Roth et al., CVPR 2022, run through the **Anomalib** library (Akcay et al., arXiv:2202.08341). See the Anomalib repository for its licence.

## Use of AI tools

We used Claude (Anthropic) as an assistant. It helped with:
- writing and debugging notebook code and the helper scripts (`yolo/utils.py`, the data-conversion scripts, `comparison/compare.py`),
- designing the experiments,
- explaining steps and interpreting results,
- first drafts of parts of the reports.

All experiments were run by us in Colab, and we reviewed the code, the results and the text before submitting.

