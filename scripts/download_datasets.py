from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOWNLOADS = RAW / "downloads"

GEOLIFE_URL = (
    "https://download.microsoft.com/download/f/4/8/"
    "f4894aa5-fdbc-481e-9285-d5f8c4c4f039/Geolife%20Trajectories%201.3.zip"
)
PORTO_URL = (
    "https://archive.ics.uci.edu/static/public/339/"
    "taxi%2Bservice%2Btrajectory%2Bprediction%2Bchallenge%2Becml%2Bpkdd%2B2015.zip"
)
TDRIVE_PAGE = "https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/"
TDRIVE_SHARE = "https://1drv.ms/u/s!AsWQUIUFkRXPgsN6OCa9OB-qziGfhA"
TDRIVE_DIRECT = (
    "https://onedrive.live.com/download?cid=CF159105855090C5"
    "&resid=CF159105855090C5%2141466&authkey=!AN6OCa9OB-qziGfhA"
)


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "GNN-TrajGAN/1.0"})
    print(f"Downloading: {url}\nTarget: {target}")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        received = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            received += len(block)
            if total:
                print(f"\r{received / 1024**2:.1f}/{total / 1024**2:.1f} MiB", end="")
    print()
    temporary.replace(target)


def safe_extract(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            destination = (output_dir / member.filename).resolve()
            if root not in destination.parents and destination != root:
                raise RuntimeError(f"Unsafe ZIP member: {member.filename}")
        archive.extractall(output_dir)


def handle_geolife(force: bool) -> None:
    output = RAW / "geolife"
    marker = output / "Geolife Trajectories 1.3" / "Data"
    archive = DOWNLOADS / "Geolife_Trajectories_1.3.zip"
    if marker.exists() and not force:
        print("GeoLife already exists; skipping.")
        return
    download(GEOLIFE_URL, archive)
    if output.exists() and force:
        shutil.rmtree(output)
    safe_extract(archive, output)


def handle_porto(force: bool) -> None:
    output = RAW / "porto"
    archive = DOWNLOADS / "porto_uci_339.zip"
    if (output / "train.csv.zip").exists() and not force:
        print("Porto already exists; skipping.")
        return
    download(PORTO_URL, archive)
    if output.exists() and force:
        shutil.rmtree(output)
    safe_extract(archive, output)


def handle_tdrive(force: bool) -> None:
    output = RAW / "tdrive"
    expected = output / "taxi_log_2008_by_id"
    if expected.exists() and any(expected.rglob("*.txt")) and not force:
        print("T-Drive already exists; skipping.")
        return
    archive = DOWNLOADS / "tdrive_microsoft.zip"
    try:
        download(TDRIVE_DIRECT, archive)
        if not zipfile.is_zipfile(archive):
            raise RuntimeError("Microsoft response is not a ZIP archive")
        if output.exists() and force:
            shutil.rmtree(output)
        safe_extract(archive, output)
        files = list(output.rglob("*.txt"))
        if not files:
            raise RuntimeError("No T-Drive txt files found after extraction")
        expected.mkdir(parents=True, exist_ok=True)
        for file in files:
            destination = expected / file.name
            if file.resolve() != destination.resolve():
                shutil.move(str(file), str(destination))
        print(f"Prepared T-Drive under {expected}")
    except Exception as exc:
        print(f"Automatic T-Drive download failed: {exc}")
        print("Download it from the official Microsoft page and extract taxi txt files to:")
        print(expected)
        print(TDRIVE_PAGE)
        print(TDRIVE_SHARE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public datasets used by GNN-TrajGAN")
    parser.add_argument("datasets", nargs="*", choices=["tdrive", "geolife", "porto"], default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    selected = {"tdrive", "geolife", "porto"} if args.all or not args.datasets else set(args.datasets)
    if "geolife" in selected:
        handle_geolife(args.force)
    if "porto" in selected:
        handle_porto(args.force)
    if "tdrive" in selected:
        handle_tdrive(args.force)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
