"""Download the raw datasets into data/raw/ (nothing here is committed).

    python scripts/download_data.py --dataset cmapss   # NASA C-MAPSS, no account needed
    python scripts/download_data.py --dataset azure    # Kaggle, needs API credentials (see data/README.md)
    python scripts/download_data.py --dataset all
"""

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

CMAPSS_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
CMAPSS_FILES = [f"{kind}_FD00{i}.txt" for kind in ("train", "test", "RUL") for i in range(1, 5)] + ["readme.txt"]
AZURE_SLUG = "arnabbiswas1/microsoft-azurepredictive-maintenance"
AZURE_FILES = [f"PdM_{t}.csv" for t in ("telemetry", "errors", "failures", "machines", "maint")]


def download_cmapss(root: Path) -> bool:
    dest = root / "cmapss"
    if all((dest / f).exists() for f in CMAPSS_FILES):
        print(f"C-MAPSS already present in {dest}")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading C-MAPSS from {CMAPSS_URL} ...")
    with urllib.request.urlopen(CMAPSS_URL) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    inner_name = next(n for n in outer.namelist() if n.endswith("CMAPSSData.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    for name in CMAPSS_FILES:  # write known file names only (no paths taken from the archive)
        (dest / name).write_bytes(inner.read(name))
    print(f"C-MAPSS -> {dest}")
    return True


def download_azure(root: Path) -> bool:
    dest = root / "azure"
    if all((dest / f).exists() for f in AZURE_FILES):
        print(f"Azure PdM already present in {dest}")
        return True
    try:
        from dotenv import load_dotenv

        load_dotenv()  # KAGGLE_USERNAME / KAGGLE_KEY may live in .env
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {AZURE_SLUG} from Kaggle ...")
        api.dataset_download_files(AZURE_SLUG, path=str(dest), unzip=True, quiet=False)
    except Exception as e:  # missing credentials raise at import/authenticate time
        print(f"Azure download failed: {e}\n"
              "Set up Kaggle credentials (see data/README.md), or download the 5 PdM_*.csv files\n"
              f"from https://www.kaggle.com/datasets/{AZURE_SLUG} into {dest}/", file=sys.stderr)
        return False
    print(f"Azure PdM -> {dest}")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", choices=["cmapss", "azure", "all"], default="all")
    p.add_argument("--root", default="data/raw")
    args = p.parse_args()
    root = Path(args.root)
    ok = True
    if args.dataset in ("cmapss", "all"):
        ok &= download_cmapss(root)
    if args.dataset in ("azure", "all"):
        ok &= download_azure(root)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
