# Image-level selective screening for acid-fast bacilli with conformal sensitivity guarantees under microscope shift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25506067.svg)](https://doi.org/10.5281/zenodo.25506067)

Code, data splits, per-image scores and trained weights for the paper

> Kazm AA. *Image-Level Selective Screening for Acid-Fast Bacilli with Conformal Sensitivity Guarantees under Microscope Shift.* (under review)

Ammar A. Kazm, Computer Department, College of Education for Pure Sciences, Wasit University, 52001 Alkut, Iraq.

The work uses only two public datasets. No images are redistributed here: download them from their original sources (below) and place them as described.

## Repository layout

| Folder | Contents |
|---|---|
| `afbcp/` | Small Python package (NumPy and pandas only): image scores, split-conformal thresholds, the three-way rule, conformal risk control and AUROC |
| `scripts/reproduce_tables.py` | Recomputes Tables 3, 4 and 6 (and the per-seed values behind Tables 7 and 8) from the released score files and compares them with the paper |
| `code/training/` | Detector training and scoring scripts (YOLO11s and YOLO11n, all seeds), the artefact box dump (Experiment 3) and the rect=False re-scoring script |
| `code/figures/` | `render_fig_s1.py`, which draws Supplementary Fig. S1 |
| `analysis/` | The complete analysis record: every analysis cell in the order it was run, with its recorded output (`.ipynb`), and the same code as a plain script (`.py`) |
| `data/splits/` | `split_dedup.csv` (deduplicated Mendeley split, seed 42), `master_table.csv` (all images of both datasets with metadata and near-duplicate group), `znsm_removed_and_duplicates.csv` (ZNSM-iDB byte-identical copies and conflicting-label images) |
| `data/mendeley_labels_dedup/` | YOLO box labels of the 1,283 deduplicated Mendeley images (train/val/test), with the one relabelled box (class 1 to 0) |
| `data/data.yaml` | Ultralytics dataset file |
| `results/scores/` | Per-image ZNSM-iDB scores (`scores_znsm_images_*.csv`, top-50 confidences per image) and per-image Mendeley scores (`scores_mendeley_boxes_*.csv`) for every detector and seed |
| `results/summaries/` | Test-split metrics, training arguments, training curves and logs of every run |
| `results/analyses/` | Tables behind the results: test-only CRC, seed variation, controlled YOLO11n vs YOLO11s comparison, folder analysis (Experiment 1), sharpness/autofocus, figure data |
| `results/reproduced/` | Output of `scripts/reproduce_tables.py` |
| `results/intermediate/` | Outputs of early pipeline stages, kept for transparency; the numbers in the paper come from the analysis record and the files above |
| `figures/` | Main figures and Supplementary Fig. S1 |
| `release_assets/` | Not part of the git tree: trained weights (`*_best.pt`) and the Experiment 3 box dump (`exp3_znsm_boxes.zip`); upload them as a GitHub Release |

## Detector runs

| Run name | Model | Input | Batch | Seed | Notes |
|---|---|---|---|---|---|
| `y11s1280` | YOLO11s | 1,280 | 4 | 0 | Detector shown in Figs. 2–4; interrupted once and resumed |
| `y11s1280_s1`, `y11s1280_s2` | YOLO11s | 1,280 | 4 | 1, 2 | Seed 2 stopped at epoch 83 (early stopping) |
| `baseline_yolo11n` | YOLO11n | 1,024 | 8 | 0 | Default augmentation |
| `stainaug_yolo11n` | YOLO11n | 1,024 | 8 | 0 | Stronger colour and geometric augmentation |
| `y11n1280_s0`–`_s2` | YOLO11n | 1,280 | 4 | 0–2 | Controlled comparison with YOLO11s |

Score files ending in `_rectF` were re-scored with `rect=False` (`rescore_rectF.py`) for the first three detectors (`y11s1280`, `baseline_yolo11n` = files without a model suffix, `stainaug`). The later runs (`_s1`, `_s2`, `y11n1280_*`) were scored with `rect=False` from the start. The image score used in the paper is the mean of the 10 highest detection confidences (0 if none).

## Data

No images are redistributed here. The Mendeley ZN dataset is at https://data.mendeley.com/datasets/34gymtj5yc/9 (CC BY 4.0). ZNSM-iDB is made freely available by its developers (http://14.139.240.55/znsm). Cite both datasets when using the images.

1. **Mendeley ZN sputum smear dataset (source domain)** [ref. 28 of the paper]. Download it and copy the JPEG images named in `data/splits/split_dedup.csv` into `data_clean/yolo_mendeley/images/{train,val,test}/` according to the `new_split` column; the labels are in `data/mendeley_labels_dedup/`.
2. **ZNSM-iDB (target domain, three microscopes)** [ref. 29]. Download it to `dataset/ZNSMiDB (2)/`. Exclusions are listed in `data/splits/znsm_removed_and_duplicates.csv`.

## Reproducing the tables without retraining

The score files in `results/scores/` hold everything needed for the conformal analyses, so the main tables can be recomputed on a CPU in a few minutes:

```bash
pip install numpy pandas
python scripts/reproduce_tables.py            # writes results/reproduced/*.csv
python scripts/reproduce_tables.py --quick    # fewer random draws, for a quick check
```

The script prints each value next to the value reported in the paper and flags any difference larger than rounding. With the full number of random draws, Tables 3, 4 and 6 are reproduced to the last printed digit. The per-seed three-way rates behind Table 8 were drawn with a different random sequence in the paper and agree within Monte Carlo error (about ±1 percentage point).

Main functions in `afbcp`:

| Function | Purpose |
|---|---|
| `znsm_image_scores(scores_csv, audit_csv)` | Top-10 image scores on ZNSM-iDB, restricted to distinct, conflict-free, non-autofocus images |
| `lower_threshold(cal_pos, alpha)` | τ_lo, the floor(α(m+1))-th smallest calibration-positive score |
| `upper_threshold(cal_neg, beta)` | τ_hi, the ceil((1−β)(m+1))-th smallest calibration-negative score |
| `three_way_decision(scores, t_lo, t_hi)` | −1 negative, +1 positive, 0 refer |
| `simulate_three_way(pos, neg, alpha)` | Repeated random calibration with 20 + 20 images (Table 6) |
| `crc_box_losses`, `crc_split_eval` | Conformal risk control of the per-image miss rate of bacilli (Table 3) |
| `pac_k_lower`, `pac_k_upper` | Calibration-conditional order statistics (Section 4.7) |

## Reproducing from scratch

```bash
pip install -r requirements.txt
export PAPER4_ROOT=/path/to/project     # Windows: set PAPER4_ROOT=D:\path\to\project
python code/training/train_yolo11s_seeds.py      # YOLO11s, seeds 0-2
python code/training/train_baseline.py           # YOLO11n 1,024 px
python code/training/train_stainaug.py           # YOLO11n + stain augmentation
python code/training/exp4_train_controlled.py    # YOLO11n 1,280 px, seeds 0-2
python code/training/exp3_dump_znsm_boxes.py     # box positions for the artefact analysis
```

Training was run on an RTX 3060 Laptop GPU (6 GB) with Python 3.13, PyTorch 2.16 and Ultralytics 8.4.248; each run took 1.2–2.5 h. To skip training, download the weights from the Release, or start directly from the score files in `results/scores/`.

The conformal calibration, three-way rule, transfer, folder and artefact analyses are in `analysis/paper4_analysis_record.ipynb`. It is the full chronological record (132 cells), including exploratory and superseded steps, rather than a cleaned pipeline. In it, `/mnt/user-data/folders/paper4` is the project root.

## Note on one training label

The original Mendeley label file of `sputum_val_0019` (moved to the training split by the deduplicated split) holds one box without a trailing newline, and this box was lost when the labels were converted. The detectors were therefore trained on 8,476 training boxes, and 28 training images had empty label files (27 in the original annotations). The files in `data/mendeley_labels_dedup/` are the ones used for training and are released unchanged; validation and test labels are unaffected.

## Licence

Code in this repository: MIT (see `LICENSE`). The Mendeley ZN dataset is released under CC BY 4.0; the derived labels and splits here are shared under the same licence and require citing that dataset. ZNSM-iDB states no licence beyond being freely available, so its images are not redistributed; only file names, labels from its folder structure and detector scores are included, and the dataset should be cited when they are used. Training uses Ultralytics YOLO11, which is licensed under AGPL-3.0; check its terms before reusing the trained weights.

## Citation

The code, splits and scores (release v1.0.0) are archived on Zenodo:

> Kazm AA. *Image-Level Selective Screening for Acid-Fast Bacilli with Conformal Sensitivity Guarantees under Microscope Shift* (code and data), v1.0.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.25506067

To cite all versions, use the concept DOI https://doi.org/10.5281/zenodo.25506066. Machine-readable metadata are in `CITATION.cff`.
