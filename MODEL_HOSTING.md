# Hosting the two models that are too big for git

`models/ensemble.joblib` (53.5 MB) and `models/svm.joblib` (52.1 MB) are over GitHub's 50 MB
per-file warning limit, so they are not committed. The app downloads whichever of them you select,
checks its SHA256, and only then loads it. That logic is `ensure_model` in `app/streamlit_app.py`.

Recorded checksums (the same values are in `models_all/sha256.txt` and `models_all/manifest.json`):

    ensemble.joblib   92a43d603104cc59255fcc486c429466b168b52d1a1b8838871500cec0b4d46f
    svm.joblib        7ea233e4de17f4025a477c270915b62fd1ed66a8fc1961939dcebdd2919f54a1

## 0. Reassemble the two files first

In this Drive folder the two models are stored as three byte-exact parts each, because Drive
transfers here cap at 25 MiB per file. Reassemble and verify before publishing them anywhere:

    cd ~/RoadDamage_PR
    cat models_all/ensemble.joblib.part-00 models_all/ensemble.joblib.part-01 \
        models_all/ensemble.joblib.part-02 > models/ensemble.joblib
    cat models_all/svm.joblib.part-00 models_all/svm.joblib.part-01 \
        models_all/svm.joblib.part-02 > models/svm.joblib
    sha256sum models/ensemble.joblib models/svm.joblib

The two hashes must be the ones above. If they are not, do not publish the file.

## Option A: Hugging Face Hub (recommended)

No per-file limit worth worrying about, resumable downloads, and a stable public URL. Needs a free
account and a token with write scope from https://huggingface.co/settings/tokens.

    pip install -U huggingface_hub
    huggingface-cli login                 # paste the write token when asked
    huggingface-cli repo create roaddamage-models --repo-type model

    huggingface-cli upload hassanmostafa7sn/roaddamage-models models/ensemble.joblib ensemble.joblib
    huggingface-cli upload hassanmostafa7sn/roaddamage-models models/svm.joblib svm.joblib

That is the URL shape the app already defaults to:

    https://huggingface.co/hassanmostafa7sn/roaddamage-models/resolve/main/ensemble.joblib
    https://huggingface.co/hassanmostafa7sn/roaddamage-models/resolve/main/svm.joblib

Open both in a browser once: a public repo downloads the file straight away. If you leave the repo
private, the plain URL needs an auth header the app does not send, so either make it public or host
the files somewhere reachable.

## Option B: GitHub Releases

No extra account, 2 GB per asset, and the files live next to the code. Needs the GitHub CLI
(`gh`) logged in.

    gh auth login
    cd ~/RoadDamage_PR
    gh release create v1.0-models models/ensemble.joblib models/svm.joblib \
        --title "Trained models v1.0" \
        --notes "Track A final models. SHA256 in models_all/sha256.txt."

The asset URLs are then:

    https://github.com/grandtokenalgorithm/Pattern-Recognition/releases/download/v1.0-models/ensemble.joblib
    https://github.com/grandtokenalgorithm/Pattern-Recognition/releases/download/v1.0-models/svm.joblib

Point the app at that release instead of Hugging Face:

    export RDD_MODEL_BASE_URL=https://github.com/grandtokenalgorithm/Pattern-Recognition/releases/download/v1.0-models
    streamlit run app/streamlit_app.py

On Windows PowerShell the first line is
`$env:RDD_MODEL_BASE_URL="https://github.com/grandtokenalgorithm/Pattern-Recognition/releases/download/v1.0-models"`.

The release has to exist before the URL resolves; open one asset in a browser after publishing to
confirm the tag name is exactly `v1.0-models`.

## What the app does on first start

  - file absent: downloads it to `<name>.part`, checks the SHA256, and only then renames it into
    `models/`. An interrupted or corrupted download never leaves a broken model behind.
  - file present and matching: loads it immediately.
  - file present and not matching: refuses to load it and says which file to delete.
  - download fails: shows the URL it tried in the sidebar and keeps nothing.

There is also a "Download them now" button in the sidebar, so both files can be fetched before you
pick one. Nothing is downloaded until you run the app.

## Checking what you published

    sha256sum models/ensemble.joblib models/svm.joblib
    curl -L https://huggingface.co/hassanmostafa7sn/roaddamage-models/resolve/main/ensemble.joblib | sha256sum

Both lines must print the same hash for each file. If the second command prints a different hash, the
upload did not finish and the app will reject the download, which is the intended behaviour.
