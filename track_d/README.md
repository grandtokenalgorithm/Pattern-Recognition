# Track D: IRD-Dataset (Iraq, dashcam) as extra training data

**Verdict: negative. IRD does not help, so it is dropped.** Adding it costs 0.0031 CV accuracy and
0.0022 macro-F1 on the original-source folds, and it makes the two classes it barely contains worse.
The current configuration is unchanged and nothing in `models/` or the frozen test evaluation was touched.

## What the data is

IRD-Dataset, Zenodo record [21370736](https://doi.org/10.5281/zenodo.21370736), version 1.0.0,
licence **CC BY 4.0**. A public, anonymised Iraqi paved-road surface dataset collected in Baghdad with
dashcam, drone and mobile cameras: 4,352 images with YOLO bounding-box and polygon annotations, plus
segmentation masks and per-image GPS metadata. Authors: Zainab J. Ahmed, Hussein K. Khafaji.

Only the **dashcam** subset is used here: `IRD-Dataset_v1.0.0_images_Dashcam.zip` (2.5 GB, 1,006 images)
plus `IRD-Dataset_v1.0.0_labels_bbox.zip` and `IRD-Dataset_v1.0.0_gps_metadata.zip`. The drone and mobile
archives (20.9 GB) and the masks were deliberately not downloaded.

## Class mapping

| IRD id | IRD name | mapped to |
|---|---|---|
| 0 | D00_LongitudinalCrack | D00 |
| 1 | D10_TransverseCrack | D10 |
| 2 | D20_AlligatorCrack | D20 |
| 3 | D40_Pothole | D40 |
| 4 | SpeedBump | dropped (not a defect) |

Images whose label file has no box in classes 0-3 are dropped rather than kept as background:
202 of the 1,006 dashcam images. There are no speed-bump boxes in the dashcam subset.

## How consecutive captures are grouped

IRD has no official split, and consecutive dashcam frames are near-duplicates of the same stretch of road,
so grouping by image would put one road in several folds. Images are grouped into **capture sequences**
using the GPS metadata: a new sequence starts when the per-image clock resets or jumps by more than 3 s,
or when the camera has moved more than 25 m since the previous frame (haversine distance on lat/lon).

1,006 images fall into 516 sequences. The 1,605 patches used here come from 375 of them.

## What was built

- Crops: box to crop with **margin 0**, saved at **128 px and 64 px** (INTER_AREA, JPEG 92), the same
  recipe as the current best setting.
- Features: the Track A descriptor stack, `extract_from_path_v2(..., mode="squash")` at both scales,
  concatenated to 2,380 dimensions. Identical space to the current model, so the comparison is apples to
  apples.
- A `source` column fixed at `IRD`, and the sequence id, carried in `metadata_trackD.csv`.

Class mix, which explains the result:

| class | patches | sequences |
|---|---:|---:|
| D00 | 1,017 | 269 |
| D10 | 350 | 143 |
| D40 | 174 | 107 |
| D20 | 64 | 39 |
| total | 1,605 | 375 |

## The experiment

Train only. IRD rows are appended to the **fitting set of every fold** and never to a validation fold, so
every reported number is measured on original-source validation patches. Model fixed at the current
HGB 120 configuration; nothing was tuned on IRD. Folds are the original grouped folds by `source_image_id`.

| config | CV accuracy | CV macro-F1 | D00 recall | D10 recall | D20 recall | D40 recall | Czech | India | Japan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current data only | 0.8133 | 0.8200 | 0.7967 | 0.8305 | 0.8240 | 0.8100 | 0.8571 | 0.8170 | 0.7983 |
| current + IRD | 0.8102 | 0.8178 | 0.8293 | 0.8487 | 0.7879 | 0.8019 | 0.8613 | 0.8138 | 0.7933 |
| delta | **-0.0031** | **-0.0022** | +0.0326 | +0.0182 | -0.0361 | -0.0081 | +0.0042 | -0.0032 | -0.0050 |

Per fold, accuracy: fold 0 0.8167 to 0.8181, fold 1 0.8194 to 0.8199, fold 2 0.8040 to 0.7933. Two folds
move up by less than 0.002, one fold drops by 0.011.

## Why it failed

The effect follows the class mix. IRD is 63% D00 and adds 350 D10 patches, and those two recalls go up.
It contains only 64 D20 patches and 174 D40, and D20 recall falls 3.6 points and D40 0.8, which is more
than the D00/D10 gains are worth. A dashcam source shot in Baghdad also looks nothing like the Japanese
and Indian inspection images that make up most of the frozen test split: the Japan subset is the one that
gets worse (0.7983 to 0.7933). This is the same pattern as the four-RDD-countries addition in phase 2:
extra data from a different capture style did not transfer, and the honest move is to drop it.

## Files

| file | what |
|---|---|
| `metadata_trackD.csv` | every converted patch: source, image, class, sequence, GPS, box |
| `crops_m0_s128/`, `crops_m0_s64/` | the converted crops (`track_d_crops.zip` on Drive) |
| `features_v2_m00_s128_trackD.npz`, `features_v2_m00_s64_trackD.npz` | the feature blocks |
| `cv_table_trackD.csv` | the table above |
| `convert_ird.py`, `features_trackd.py`, `cv_trackd.py` | the code, in order |

Two rows for these two configs were appended to `results/tables/improvement_log.csv` under the `trackD`
tag, which is how every experiment in this project is logged. No existing row was modified.

## What would have to change for a retry

A source would need real D20 volume (hundreds of patches, not 64) and a capture style closer to the
inspection images in the test split. Adding more D00 from a dashcam cannot fix the D00/D20 confusion that
is the actual error budget.
