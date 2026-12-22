# Dataset license and redistribution

This repository does **not** contain the road-damage images, their annotations, or
any derived crop. They are downloaded at run time by `notebooks/00_setup_and_data_download.ipynb`.

## What is downloaded

**RDD2022 — the multi-national Road Damage Dataset released through CRDDC 2022**

- Authors: Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal, Yoshihide Sekimoto
- Article: *RDD2022: A multi-national image dataset for automatic Road Damage Detection*,
  Geoscience Data Journal, 11(4), 846-862, 2024. DOI: 10.1002/gdj3.261
- Official distribution: Figshare, DOI `10.6084/m9.figshare.21431547`
  (article id 21431547, archive `RDD2022_released_through_CRDDC2022.zip`, 13.2 GB)
- Upstream project page: https://github.com/sekilab/RoadDamageDetector

The code in `src/download.py` fetches that archive over HTTP range requests and
extracts only the nested per-country archives it needs.

## Terms

The dataset is distributed by its authors under **their own terms**, not under this
repository's MIT license. Consult the Figshare record and the upstream README before
using the images, and cite the article above in any publication that uses them.

- Do not re-host the images, the annotations, the crops, or a mirror of the archive.
- Do not commit them to this repository (they are covered by `.gitignore`).
- If you publish results, cite the RDD2022 article and the CRDDC 2022 challenge.

## What this repository does contain

Only code, notebooks with their executed outputs, result tables (CSV), figures (PNG)
and documentation. Figures may show sample road patches for illustration; those are
derived from the dataset and are covered by the dataset's terms as well.

## Code license

The source code, notebooks and documentation in this repository are released under
the MIT license (see `LICENSE`).
