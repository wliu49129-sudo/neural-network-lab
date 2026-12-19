"""Verify that an extracted launch package starts, infers, stops, and reuses its cache."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, ProxyHandler, build_opener
from zipfile import ZipFile

CLIENT = build_opener(ProxyHandler({}))
PORTS = range(8765, 8777)


def state(port):
    try:
        with CLIENT.open(f"http://127.0.0.1:{port}/launcher/state", timeout=0.4) as response:
            result = json.load(response)
        if result.get("app") == "neural-network-lab":
            return result
    except (OSError, URLError, ValueError):
        pass
    return None


@contextmanager
def started(folder, timeout, extra_env=None):
    occupied = {port for port in PORTS if state(port)}
    name = "Start-Neural-Network-Lab.exe" if os.name == "nt" else "Start-Neural-Network-Lab"
    command = folder / name
    process = subprocess.Popen([str(command), "--no-browser"],
                               env={**os.environ, **(extra_env or {})})
    origin = None
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and process.poll() is None:
            for port in PORTS:
                status = state(port) if port not in occupied else None
                if not status:
                    continue
                origin = f"http://127.0.0.1:{port}"
                if status["phase"] == "error":
                    raise RuntimeError("\n".join(status["lines"]))
                if status["phase"] == "ready":
                    yield origin
                    return
            time.sleep(1)
        raise RuntimeError("The launch package never became ready")
    finally:
        if origin and process.poll() is None:
            try:
                with CLIENT.open(Request(origin + "/launcher/stop", method="POST",
                                         headers={"Origin": origin}), timeout=5):
                    pass
            except OSError:
                pass
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        log = folder / ".runtime" / "startup.log"
        if log.is_file():
            print(log.read_text(encoding="utf-8", errors="replace")[-4500:], flush=True)


def smoke(folder):
    expected = {"yolo", "resnet", "vit", "alexnet", "efficientnet", "swin",
                "faster", "deeplab", "unet", "maskrcnn", "vmamba"}
    with started(folder, timeout=480) as origin:
        with CLIENT.open(origin + "/api/status", timeout=10) as response:
            status = json.load(response)
        models = {entry["id"] for entry in status["models"] if entry["ready"]}
        assert models == expected and not status["missing"], status
        request = Request(origin + "/api/infer", data=(folder / "app" / "bus.jpg").read_bytes(),
                          headers={"Origin": origin, "Content-Type": "image/jpeg",
                                   "X-Models": ",".join(sorted(expected))})
        with CLIENT.open(request, timeout=90) as response:
            events = [json.loads(line) for line in response]
        errors = [item for item in events if item["type"] == "error"]
        assert not errors, errors
        assert {item["id"] for item in events if item["type"] == "model"} == expected
        assert events[-1]["type"] == "done"
        print("Real image inference succeeded with all 11 models.", flush=True)
    offline = {"UV_OFFLINE": "1", "HTTPS_PROXY": "http://127.0.0.1:1",
               "HTTP_PROXY": "http://127.0.0.1:1"}
    with started(folder, timeout=45, extra_env=offline) as origin:
        with CLIENT.open(origin + "/api/status", timeout=10) as response:
            assert not json.load(response)["missing"]
        print("Offline restart reused the environment and cached weights.", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="neural lab 测试 ") as temp:
        if args.archive.suffix == ".zip":
            with ZipFile(args.archive) as source:
                source.extractall(temp)
        else:
            with tarfile.open(args.archive) as source:
                source.extractall(temp, filter="data")
        smoke(next(Path(temp).iterdir()))


if __name__ == "__main__":
    main()
