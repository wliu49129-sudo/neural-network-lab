"""Fetch the official pretrained checkpoints used by the local lab."""

from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.request import urlopen

DIRECTORY = Path(__file__).resolve().parent / ".inference-cache" / "weights"
CHECKPOINTS = (
    ("resnet50-0676ba61.pth", "https://download.pytorch.org/models/resnet50-0676ba61.pth",
     "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"),
    ("vit_b_16-c867db91.pth", "https://download.pytorch.org/models/vit_b_16-c867db91.pth",
     "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"),
    ("yolo11n.pt", "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
     "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    ("alexnet-owt-7be5be79.pth", "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
     "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"),
    ("efficientnet_b0_rwightman-7f5810bc.pth",
     "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
     "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"),
    ("swin_t-704ceda3.pth", "https://download.pytorch.org/models/swin_t-704ceda3.pth",
     "704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b"),
    ("fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
     "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
     "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"),
    ("deeplabv3_mobilenet_v3_large-fc3c493d.pth",
     "https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth",
     "fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70"),
    ("unet_carvana_scale0.5_epoch2.pth",
     "https://github.com/milesial/Pytorch-UNet/releases/download/v3.0/unet_carvana_scale0.5_epoch2.pth",
     "0e3683e13f41beb59f3d547a8b600baad7c5bf332f00f405a088a6f43ce1a54a"),
    ("maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
     "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
     "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"),
    ("vssm1_tiny_0230s_ckpt_epoch_264.pth",
     "https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm1_tiny_0230s_ckpt_epoch_264.pth",
     "d855b57224a652bc692804932f88dc3a39b9028e64be99f745a7fd6792ca672a"),
)


def verified(path, checksum):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == checksum


def download(url, pending):
    with urlopen(url, timeout=45) as response, pending.open("wb") as destination:
        total = int(response.headers.get("Content-Length", 0))
        received = 0
        next_notice = 16 * 1024 * 1024
        while chunk := response.read(1024 * 1024):
            destination.write(chunk)
            received += len(chunk)
            if received >= next_notice:
                full_size = f" / {total / 2**20:.0f} MiB" if total else ""
                print(f"  {received / 2**20:.0f} MiB{full_size}", flush=True)
                next_notice += 16 * 1024 * 1024


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for index, (filename, url, checksum) in enumerate(CHECKPOINTS, 1):
        target = DIRECTORY / filename
        if verified(target, checksum):
            print(f"{filename}: already verified", flush=True)
            continue
        pending = target.with_suffix(target.suffix + ".partial")
        print(f"[{index}/{len(CHECKPOINTS)}] Downloading {filename}", flush=True)
        for attempt in range(1, 4):
            try:
                download(url, pending)
                if not verified(pending, checksum):
                    raise RuntimeError(f"Integrity check failed for {filename}.")
                pending.replace(target)
                print(f"{filename}: verified", flush=True)
                break
            except (OSError, HTTPException, RuntimeError) as error:
                pending.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                print(f"{filename}: retry {attempt}/2 ({error})", flush=True)
                sleep(attempt * 2)


if __name__ == "__main__":
    main()
