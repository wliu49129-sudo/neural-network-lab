"""Build the x86-64 Windows and Linux archives using Python 3.11+ and Go."""

import argparse
import hashlib
from pathlib import Path
import os
import shutil
import stat
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
UV_RELEASE = "0.14.0"
UV_ASSETS = {
    "windows": (
        "uv-x86_64-pc-windows-msvc.zip",
        "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f",
    ),
    "linux": (
        "uv-x86_64-unknown-linux-gnu.tar.gz",
        "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9",
    ),
}
APP_FILES = (
    "index.html", "models.html", "models.css", "models.js", "models-data.js",
    "model-structures.js", "model-compare.html", "model-compare.css", "model-compare.js",
    "inference.html", "inference.css", "inference.js", "inference-setup.html",
    "inference_server.py", "extra_vision_models.py", "prepare_weights.py", "bus.jpg",
    "vendor/vmamba.py", "vendor/VMamba-LICENSE.txt",
)


def fetch(url, output):
    with urlopen(url, timeout=60) as response, output.open("wb") as file:
        shutil.copyfileobj(response, file)


def copy_uv(system, download_dir, tools):
    filename, sha256 = UV_ASSETS[system]
    archive = download_dir / filename
    if not archive.is_file():
        fetch(f"https://github.com/astral-sh/uv/releases/download/{UV_RELEASE}/{filename}", archive)
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch: {filename}")
    if system == "windows":
        with ZipFile(archive) as source, (tools / "uv.exe").open("wb") as output:
            with source.open("uv.exe") as executable:
                shutil.copyfileobj(executable, output)
    else:
        with tarfile.open(archive) as source, (tools / "uv").open("wb") as output:
            with source.extractfile("uv-x86_64-unknown-linux-gnu/uv") as executable:
                shutil.copyfileobj(executable, output)
        (tools / "uv").chmod(0o755)


def add_licenses(download_dir, tools):
    go_root = Path(subprocess.check_output(["go", "env", "GOROOT"], text=True).strip())
    shutil.copyfile(go_root / "LICENSE", tools / "Go-LICENSE.txt")
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        license_file = download_dir / f"uv-{UV_RELEASE}-{name}"
        if not license_file.is_file():
            fetch(f"https://raw.githubusercontent.com/astral-sh/uv/{UV_RELEASE}/{name}", license_file)
        shutil.copyfile(license_file, tools / f"uv-{name}.txt")


def make_package(system, download_dir, output_dir, staging):
    name = f"Neural-Network-Lab-{system}-x64"
    folder = staging / name
    app = folder / "app"
    tools = folder / "tools"
    tools.mkdir(parents=True)
    for file in APP_FILES:
        destination = app / file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / file, destination)
    shutil.copyfile(ROOT / "launcher" / "START-HERE.txt", folder / "START-HERE.txt")
    copy_uv(system, download_dir, tools)
    add_licenses(download_dir, tools)
    command = ["go", "build", "-trimpath"]
    filename = "Start-Neural-Network-Lab"
    if system == "windows":
        command.extend(("-ldflags", "-H=windowsgui"))
        filename += ".exe"
    executable = folder / filename
    subprocess.run(command + ["-o", str(executable), "."], cwd=ROOT / "launcher",
                   env={**os.environ, "GOOS": system, "GOARCH": "amd64", "CGO_ENABLED": "0"},
                   check=True)
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if system == "windows":
        result = output_dir / f"{name}.zip"
        with ZipFile(result, "w", ZIP_DEFLATED) as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(staging))
    else:
        result = output_dir / f"{name}.tar.gz"
        with tarfile.open(result, "w:gz") as archive:
            archive.add(folder, arcname=name)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--downloads", type=Path)
    parser.add_argument("--platform", choices=("windows", "linux"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="neural-lab-packages-") as temp:
        staging = Path(temp)
        downloads = args.downloads.resolve() if args.downloads else staging
        downloads.mkdir(parents=True, exist_ok=True)
        for system in [args.platform] if args.platform else UV_ASSETS:
            make_package(system, downloads, output, staging)


if __name__ == "__main__":
    main()
