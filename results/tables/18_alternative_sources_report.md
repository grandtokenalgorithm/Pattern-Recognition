# Alternative data sources: candidate report

Purpose: list what else could supply D20 (alligator) / D40 (pothole) or D00 (crack) patches, and
whether it is usable at all. **Nothing was downloaded.** Every row below was checked by reading
the source page or its API; the exact URL is given so the claim can be re-checked.

The bar for a candidate: it must be downloadable inside a Colab session without a human in the
loop, its licence must allow academic use, and its labels must be mappable to the four RDD2022
classes without inventing them.

## Candidates

### 1. RDD2022 full archive (the dataset we already use) - verified, no new licence

- Figshare record: https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- DOI `10.6084/m9.figshare.21431547`, one archive `RDD2022_released_through_CRDDC2022.zip`, 13.26 GB.
- Direct download URL from the Figshare API: `https://ndownloader.figshare.com/files/38030910` - so it is
  scriptable (`src/download.py` already streams it with HTTP range requests).
- **Licence: the Figshare record declares none** (API `license` field is `null`; the page shows no
  licence). Terms therefore rest on the authors' own wording, which is why the repo's
  `DATASET_LICENSE.md` says the images are "distributed by their authors under their own terms".
  This is a documented fact, not a blocker for a course project, but it means the data cannot be
  re-hosted or relicensed.
- Relevance: this is the only source whose labels are *already* in our taxonomy. Its extra country
  subsets were the experiment that failed (see `16_data_addition_negative_result.md`).

### 2. Roboflow Universe "ROAD DAMAGE" (SriSow) - verified, CC BY 4.0

- https://universe.roboflow.com/srisow/road-damage-5lxtz
- Licence shown on the page: **CC BY 4.0** (attribution required, commercial use allowed).
- ~14k images, version 2 has 18,468 images, 14 classes including `pothole`, `alligator`,
  `center crack`, `lateral crack`, `D0w0`, `wheel path crack`, plus non-damage classes
  (`crosswalk blur`, `stop line blur`, `surface wear`).
- Download: the `roboflow` pip package with a free API key (`from roboflow import Roboflow`), which
  works in Colab. No credit card, no request form.
- Relevance: the only candidate with an explicit alligator class *and* a pothole class that is
  scriptable. The classes map to our taxonomy directly (alligator -> D20, pothole -> D40,
  center/lateral crack -> D00, D0w0 -> D00).
- Caveat: community-contributed, no paper, no stated acquisition protocol, and unknown overlap
  with RDD2022 (the class names look RDD-derived, so some images may be RDD2022 itself). If it is
  used, it has to be checked for overlap with our test split before anything else.

### 3. GAPs - German Asphalt Pavement Distress (TU Ilmenau) - verified, manual request

- https://www.tu-ilmenau.de/en/university/departments/department-of-computer-science-and-automation/profile/institutes-and-groups/institute-of-computer-and-systems-engineering/group-for-neuroinformatics-and-cognitive-robotics/data-sets-code/german-asphalt-pavement-distress-dataset-gaps
- GAPs10m: 20 high-resolution images (5030 x 11505 px, pixel-level labels, 22 classes).
  GAPs v2: 2,468 grey-value images at 1920 x 1080.
- Access is through a **request form** (`Request-Gaps3.pdf` on the same site), i.e. a human has to
  ask and wait. Not usable inside an automated Colab run.
- Relevance: excellent labels (cracks and potholes at pixel level) but it is German highway
  surface, a third distribution, and the access path breaks the "scriptable" requirement.

### 4. DeepCrack benchmark - verified, non-commercial only

- https://github.com/yhlleo/DeepCrack (dataset inside `./dataset`)
- Licence: the README states the authors own the copyright in part of the images and all
  annotations and that **use is restricted to non-commercial research and educational purposes**.
- Download: `git clone` works, so it is scriptable.
- Relevance: crack images with binary masks. It gives D00-like cracks only - no alligator, no
  pothole - so it cannot help the D00-vs-D20 confusion at all (it has no D20 to learn from).

### 5. Crack500 / CFD / AigleRN (FPHB collection) - partially verified

- https://github.com/fyangneil/pavement-crack-detection (T-ITS 2019 FPHBN paper)
- The datasets are hosted on **Google Drive / OneDrive / Baidu** with share links in the README,
  not in the repository. Those links are not scriptable in a reliable way (Drive quota limits,
  Baidu needs a client), and the repo states **no licence** for them.
- Relevance: cracks only, same limitation as DeepCrack.

### 6. Kaggle mirrors of RDD2022 and pothole sets - usable only with credentials

- e.g. https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022, https://www.kaggle.com/datasets/arman120627/rdd-clean-2022
- Download needs a Kaggle account and `kaggle.json` in the Colab session. Licence is whatever the
  uploader chose, and these are re-uploads of someone else's dataset, so the terms are murkier
  than the Figshare original. No advantage over the official archive.

## What this means for the project

1. **Nothing here beats the data we have.** The only candidate that is both scriptable and
   label-compatible is the Roboflow set, and it is a community upload of uncertain provenance
   with a real risk of overlapping our own test images.
2. **Our own measurement argues against chasing more data.** The one data-addition experiment we
   ran properly (four extra RDD2022 countries, 2,824 D20/D40 patches, four weight settings) made
   grouped CV worse on every fold, every class and every source. The bottleneck is the D00-vs-D20
   boundary at 128 px, and none of these sources fix that: the crack-only sets have no D20 at all,
   and the Roboflow set's alligator images are from unknown roads.
3. **Recommendation: do not download anything now.** Finish the modelling work that is already
   ordered (soft stacking with the specialist, context margin, multi-scale). If extra data is
   still wanted afterwards, the Roboflow set is the only one worth a trial, and it must be
   deduplicated against our test split first and scored on the original-source folds exactly like
   the failed experiment, so it can be rejected on evidence rather than hope.

## Verification status

| candidate | existence | licence | scriptable in Colab | label fit |
| --- | --- | --- | --- | --- |
| RDD2022 Figshare | verified (API) | none declared | yes (direct URL) | exact |
| Roboflow ROAD DAMAGE | verified (page) | CC BY 4.0 | yes (API key) | D00/D20/D40 mappable |
| GAPs | verified (page) | not stated, request form | no | cracks/potholes, different taxonomy |
| DeepCrack | verified (repo) | non-commercial research only | yes (git) | D00 only |
| Crack500 / CFD / AigleRN | verified (repo links) | none stated | no (Drive/OneDrive/Baidu) | D00 only |
| Kaggle mirrors | verified (search) | uploader's choice | with credentials | same as RDD2022 |
