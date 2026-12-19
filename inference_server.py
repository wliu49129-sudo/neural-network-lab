"""Loopback-only inference for the Neural Network Lab."""

import argparse
import base64
import io
import json
import math
import mimetypes
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".inference-cache"
WEIGHTS = CACHE / "weights"
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "config"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models
from torchvision.ops import FrozenBatchNorm2d
from torchvision.transforms import functional as vision
from ultralytics import YOLO
from extra_vision_models import CarvanaUNet, vmamba_tiny_cpu

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
MODEL_INFO = {
    "yolo": ("YOLO11n", "yolo11n.pt"),
    "resnet": ("ResNet-50", "resnet50-0676ba61.pth"),
    "vit": ("ViT-B/16", "vit_b_16-c867db91.pth"),
    "alexnet": ("AlexNet", "alexnet-owt-7be5be79.pth"),
    "efficientnet": ("EfficientNet-B0", "efficientnet_b0_rwightman-7f5810bc.pth"),
    "swin": ("Swin-T", "swin_t-704ceda3.pth"),
    "faster": ("Faster R-CNN · MobileNet 320", "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"),
    "deeplab": ("DeepLabV3 · MobileNet", "deeplabv3_mobilenet_v3_large-fc3c493d.pth"),
    "unet": ("U-Net · Carvana", "unet_carvana_scale0.5_epoch2.pth"),
    "maskrcnn": ("Mask R-CNN · ResNet-50 FPN", "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"),
    "vmamba": ("VMamba-T · s1l8", "vssm1_tiny_0230s_ckpt_epoch_264.pth"),
}
ENSEMBLE_DEFAULT = ("yolo", "resnet", "vit")
MODEL_TASKS = {
    "yolo": "检测", "faster": "检测", "deeplab": "语义分割",
    "unet": "车辆前景分割", "maskrcnn": "实例分割", "vmamba": "ImageNet 分类",
}
CLASSIFIERS = {
    "resnet": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    "vit": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
    "alexnet": (models.alexnet, models.AlexNet_Weights.IMAGENET1K_V1),
    "efficientnet": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "swin": (models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1),
    "vmamba": (vmamba_tiny_cpu, models.ResNet50_Weights.IMAGENET1K_V1),
}
FASTER_WEIGHTS = models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
DEEPLAB_WEIGHTS = models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
MASK_WEIGHTS = models.detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1
STATIC = {
    "inference.html", "inference.css", "inference.js", "bus.jpg",
    "index.html", "models.html", "models.css", "models.js", "model-structures.js",
    "models-data.js",
    "model-compare.html", "model-compare.js", "model-compare.css",
    "inference-setup.html",
}
RGB_IMAGE_TYPES = {"JPEG", "PNG", "WEBP"}
INPUT_NOTICE = {
    "yolo": "640 × 640 保比例缩放并填充，检测框映回上传图坐标。",
    "resnet": "短边缩放到 256，中心裁剪 224 × 224，再做 ImageNet 归一化。",
    "vit": "短边缩放到 256，中心裁剪 224 × 224，再做 ImageNet 归一化。",
}
AGG_PALETTE = [[21, 34, 82], [28, 103, 143], [110, 186, 163], [243, 249, 174]]
CHANNEL_PALETTE = [[43, 80, 185], [242, 246, 246], [194, 68, 48]]
LOADED = OrderedDict()
INFERENCE_LOCK = Lock()


def image_url(image, *, jpeg=False):
    with io.BytesIO() as buffer:
        if jpeg:
            image.save(buffer, format="JPEG", quality=88)
        else:
            image.save(buffer, format="PNG", compress_level=3)
        subtype = "jpeg" if jpeg else "png"
        return "data:image/" + subtype + ";base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def preview_image(image):
    preview = image.copy()
    preview.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
    return image_url(preview, jpeg=True)


def load_image(body):
    with Image.open(io.BytesIO(body)) as raw:
        if raw.format not in RGB_IMAGE_TYPES:
            raise ValueError("请使用 JPG、PNG 或 WebP 图片。")
        if raw.width * raw.height > MAX_PIXELS:
            raise ValueError("图片像素数超过 2400 万，请先缩小。")
        if min(raw.size) < 8:
            raise ValueError("图片的高和宽至少需要 8 像素。")
        if max(raw.size) > 32 * min(raw.size):
            raise ValueError("图片的长宽比过大，请先裁剪有效区域。")
        normalized = ImageOps.exif_transpose(raw)
        if "A" in normalized.getbands() or "transparency" in normalized.info:
            rgba = normalized.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return normalized.convert("RGB")


def heatmap(matrix, signed=False):
    values = matrix.cpu().numpy()
    if signed:
        limit = max(float(np.quantile(np.abs(values), .99)), 1e-8)
        normalized = np.clip(values / limit / 2 + .5, 0, 1)
        stops = CHANNEL_PALETTE
    else:
        limit = max(float(np.quantile(values, .99)), 1e-8)
        normalized = np.clip(values / limit, 0, 1)
        stops = AGG_PALETTE
    rgb = np.stack([np.interp(normalized, np.linspace(0, 1, len(stops)), colors)
                    for colors in np.array(stops).T], axis=-1).astype(np.uint8)
    tile = Image.fromarray(rgb)
    tile.thumbnail((160, 160), Image.Resampling.BILINEAR)
    return image_url(tile)


def activation(stage, description, value, layout="map"):
    """Extract representation statistics while the corresponding module is running."""
    if layout == "patch_embed":
        channels = value[0].float()
    elif layout == "patch_tokens":
        tokens = value[0, 1:].float()
        side = math.isqrt(tokens.shape[0])
        channels = tokens.T.reshape(tokens.shape[1], side, side)
    elif layout == "vector":
        flat = value.flatten().float()
        side = 32
        padded = torch.nn.functional.pad(flat, (0, -flat.numel() % side))
        channels = padded.reshape(1, -1, side)
    elif layout == "channels_last":
        channels = value[0].permute(2, 0, 1).float()
    else:
        channels = value[0].float()

    mean_magnitude = channels.abs().mean(0)
    views = [{"label": "平均激活幅值", "image": heatmap(mean_magnitude), "signed": False}]
    if channels.shape[0] > 1:
        deviation = channels.flatten(1).std(1, unbiased=False)
        selected = deviation.topk(min(3, channels.shape[0])).indices.tolist()
        axis_name = "特征维" if layout in ("patch_embed", "patch_tokens") else "通道"
        for index in selected:
            views.append({"label": f"{axis_name} {index + 1}", "image": heatmap(channels[index], True), "signed": True})
    return {
        "title": stage,
        "description": description,
        "shape": list(value.shape),
        "views": views,
        "kind": "vector" if layout == "vector" else "feature",
    }


def projection(x=0, y=0, width=1, height=1, *, kind="full"):
    """The network's view as a normalized rectangle in original image coordinates."""
    return {"x": x, "y": y, "width": width, "height": height, "kind": kind}


def letterbox_projection(original_size, network_size):
    width, height = original_size
    target_w, target_h = network_size
    ratio = min(target_w / width, target_h / height)
    content_w, content_h = round(width * ratio), round(height * ratio)
    left = round((target_w - content_w) / 2 - .1)
    top = round((target_h - content_h) / 2 - .1)
    return projection(-left / content_w, -top / content_h,
                      target_w / content_w, target_h / content_h, kind="pad")


def center_projection(resized_size, crop_size):
    width, height = resized_size
    crop_w, crop_h = crop_size
    left = round((width - crop_w) / 2)
    top = round((height - crop_h) / 2)
    return projection(left / width, top / height, crop_w / width, crop_h / height, kind="crop")


def input_stage(tensor, model, picture, mapping, description=None):
    return {
        "title": "实际模型输入",
        "description": description or INPUT_NOTICE[model],
        "shape": list(tensor.shape),
        "views": [{"label": "实际输入图", "image": image_url(picture, jpeg=True)}],
        "projection": mapping,
        "kind": "input",
    }


def add_hooks(network, plan, frames):
    modules = dict(network.named_modules())
    handles = []

    def capture(title, description, layout, select):
        def callback(_module, _args, output):
            frames[title] = activation(title, description, select(output).detach(), layout)
        return callback

    for path, title, description, layout, *extractor in plan:
        select = extractor[0] if extractor else lambda value: value
        handles.append(modules[path].register_forward_hook(capture(title, description, layout, select)))
    return handles


def get_model(key):
    if key not in LOADED:
        path = WEIGHTS / MODEL_INFO[key][1]
        if key == "yolo":
            LOADED[key] = YOLO(str(path), task="detect")
        else:
            if key == "faster":
                network = models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
                    weights=None, weights_backbone=None, num_classes=len(FASTER_WEIGHTS.meta["categories"]),
                )
            elif key == "deeplab":
                network = models.segmentation.deeplabv3_mobilenet_v3_large(
                    weights=None, weights_backbone=None, aux_loss=True,
                    num_classes=len(DEEPLAB_WEIGHTS.meta["categories"]),
                )
            elif key == "maskrcnn":
                network = models.detection.maskrcnn_resnet50_fpn(
                    weights=None, weights_backbone=None, num_classes=len(MASK_WEIGHTS.meta["categories"]),
                    min_size=640, max_size=896, box_detections_per_img=16,
                )
                # The COCO V1 preset uses FrozenBatchNorm2d with zero epsilon in the backbone.
                for parent in list(network.backbone.body.modules()):
                    for name, layer in list(parent.named_children()):
                        if isinstance(layer, torch.nn.BatchNorm2d):
                            setattr(parent, name, FrozenBatchNorm2d(layer.num_features, eps=0.0))
            elif key == "unet":
                network = CarvanaUNet()
            elif key == "vmamba":
                network = vmamba_tiny_cpu()
            else:
                network = CLASSIFIERS[key][0](weights=None)
            state = torch.load(path, weights_only=True, map_location="cpu")
            if key == "vmamba":
                state = state["model"]
            if key == "unet":
                state.pop("mask_values", None)
            network.load_state_dict(state)
            LOADED[key] = network.eval()
    LOADED.move_to_end(key)
    if len(LOADED) > 4:
        LOADED.popitem(last=False)
    return LOADED[key]


YOLO_PLAN = [
    ("model.2", "Stem：初级特征", "学习边缘、纹理等低层响应，网格变为 160 × 160。", "map"),
    ("model.4", "骨干 P3", "步长 8 的高分辨率特征，保留较细的空间变化。", "map"),
    ("model.6", "骨干 P4", "步长 16 的中尺度特征。", "map"),
    ("model.10", "骨干 P5", "步长 32 的低分辨率深层特征，经过 SPPF 和 C2PSA。", "map"),
    ("model.16", "融合 P3 · 检测头输入", "经过上采样、拼接和卷积后得到的高分辨率输入。", "map"),
    ("model.19", "融合 P4 · 检测头输入", "再次融合自下而上的信号，用于中尺度预测。", "map"),
    ("model.22", "融合 P5 · 检测头输入", "深层融合特征，提供粗网格上的预测信息。", "map"),
]
RESNET_PLAN = [
    ("relu", "卷积 + BN + ReLU", "7 × 7 步长 2 后的实际激活。", "map"),
    ("maxpool", "最大池化", "取邻域的最大值，宽高各缩到 56。", "map"),
    ("layer1", "残差 Stage 1", "三组 Bottleneck，保持空间网格并扩到 256 通道。", "map"),
    ("layer2", "残差 Stage 2", "四组 Bottleneck，首块将宽高缩小到 28。", "map"),
    ("layer3", "残差 Stage 3", "六组 Bottleneck，形成 1024 × 14 × 14 的表示。", "map"),
    ("layer4", "残差 Stage 4", "三组 Bottleneck，输出 2048 × 7 × 7。", "map"),
    ("avgpool", "全局平均池化", "每个通道求一个空间均值。图中按行排列 2048 个通道值。", "vector"),
]
VIT_PLAN = [("conv_proj", "Patch 投影", "224 × 224 图像切成 14 × 14 个块，每个块投影成 768 维。", "patch_embed")]
VIT_PLAN += [
    (f"encoder.layers.encoder_layer_{i}", f"Transformer Block {i + 1}",
     "从真实输出取 196 个图像 token，按原来的 14 × 14 位置排布。CLS 仍在张量内，空间热力图只显示图像 token。",
     "patch_tokens")
    for i in range(12)
]
VIT_PLAN += [("encoder.ln", "编码器末端归一化", "归一化后的图像 token 仍可排成 14 × 14 的空间网格。", "patch_tokens")]
CLASSIFIER_PLANS = {
    "resnet": RESNET_PLAN,
    "vit": VIT_PLAN,
    "alexnet": [
        ("features.1", "首层卷积激活", "11 × 11 卷积提取初级响应。", "map"),
        ("features.5", "第二组卷积激活", "在池化后的网格中融合更大范围的特征。", "map"),
        ("features.9", "中间卷积", "空间网格缩小，在通道维组合不同模式。", "map"),
        ("features.12", "最终卷积池化", "进入分类头之前的 6 × 6 特征网格。", "map"),
    ],
    "efficientnet": [
        ("features.0", "Stem 卷积", "先下采样，再经过归一化与激活。", "map"),
        ("features.3", "浅层 MBConv", "移动倒残差块开始聚合局部纹理。", "map"),
        ("features.5", "深层 MBConv", "较小的空间网格与更宽的通道。", "map"),
        ("features.8", "分类前整合", "末端卷积整合特征，随后进行全局池化。", "map"),
    ],
    "swin": [
        ("features.0", "Patch 嵌入", "将 4 × 4 的图像块编码成二维 token 网格。", "channels_last"),
        ("features.3", "窗口注意力 Stage 2", "Patch 合并后，在窗口与移窗之间交替更新特征。", "channels_last"),
        ("features.5", "窗口注意力 Stage 3", "深层窗口通过移窗扩展上下文。", "channels_last"),
        ("norm", "分类前网格归一化", "最终的层级网格随后被汇聚为整图向量。", "channels_last"),
    ],
    "vmamba": [
        ("patch_embed", "Patch 嵌入", "将图像映射到 56 × 56 的初始特征网格。", "map"),
        ("layers.0.blocks.0.op", "SS2D 选择性扫描", "将二维特征按四个方向扫描，再合并回同一张空间网格。", "map"),
        ("layers.0.blocks", "状态空间 Stage 1", "残差状态空间块在高分辨率上聚合上下文。", "map"),
        ("layers.1.blocks", "状态空间 Stage 2", "下采样后在 28 × 28 网格做选择性扫描。", "map"),
        ("layers.2.blocks", "状态空间 Stage 3", "八个 VSS 块在 14 × 14 网格传递特征。", "map"),
        ("layers.3.blocks", "状态空间 Stage 4", "最后一级特征在 7 × 7 上聚合，送往分类头。", "map"),
        ("classifier.norm", "分类前归一化", "全局池化之前仍保留空间网格。", "map"),
    ],
}
DEEP_PLAN = [
    ("backbone.0", "浅层卷积", "MobileNet 主干的输入卷积。", "map"),
    ("backbone.4", "中间倒残差", "特征经逐级下采样，提取局部结构。", "map"),
    ("backbone", "深层空洞特征", "骨干的高层输出进入 ASPP。", "map", lambda output: output["out"]),
    ("classifier.0", "ASPP 多尺度融合", "空洞卷积分支聚合不同距离的上下文。", "map"),
]
FASTER_PLAN = [
    ("backbone.body.0", "MobileNet Stem", "检测器的预处理张量经过首层卷积。", "map"),
    ("backbone.body.4", "中间倒残差", "空间进一步下降，通道表示开始组合。", "map"),
    ("backbone.fpn", "FPN 首路特征", "FPN 结合不同层级的空间细节与语义。", "map",
     lambda output: next(iter(output.values()))),
    ("rpn.head", "RPN 目标性响应", "显示首个特征尺度的候选框目标性 logits。", "map",
     lambda output: output[0][0]),
]
MASK_PLAN = [
    ("backbone.body.relu", "主干 Stem", "首层卷积、归一化和激活产生的初级特征。", "map"),
    ("backbone.body.layer2", "主干 Stage 2", "ResNet-50 在中等分辨率提取区域特征。", "map"),
    ("backbone.body.layer4", "主干 Stage 4", "深层骨干特征参与 FPN 多尺度融合。", "map"),
    ("backbone.fpn", "FPN 高分辨率特征", "真实的 FPN 特征之一。后续 RoIAlign 为各候选区域分别取样。", "map",
     lambda output: next(iter(output.values()))),
    ("rpn.head", "RPN 首尺度目标性", "显示首尺度的区域候选目标性分数，后续会给保留实例单独预测掩码。", "map",
     lambda output: output[0][0]),
]
UNET_PLAN = [
    ("inc", "编码器 · 输入卷积", "高分辨率卷积保留车辆边缘和局部纹理。", "map"),
    ("down2", "编码器 · 中层", "经过两次池化，编码器扩大感受野。", "map"),
    ("down4", "瓶颈 · 最低分辨率", "低分辨率通道压缩整图的上下文。", "map"),
    ("up1", "解码器 · 第一次跳连", "上采样后与编码器同尺度特征拼接。", "map"),
    ("up4", "解码器 · 恢复像素网格", "恢复扫描图的空间大小，预测前景与背景两个通道。", "map"),
]
SYNC_PHASES = {
    "yolo": [0, 1, 3, 4, 7, -1],
    "resnet": [0, 1, 3, 5, 6, -1],
    "vit": [0, 1, 5, 9, 14, -1],
    "vmamba": [0, 2, 4, 5, 7, -1],
    "unet": [0, 1, 2, 3, 5, -1],
    "maskrcnn": [0, 1, 2, 3, 4, -1],
}


def yolo_result(image, confidence):
    detector = get_model("yolo")
    frames = {}
    handles = []

    def capture_input(_module, args):
        value = args[0]
        picture = vision.to_pil_image(value[0].cpu())
        mapping = letterbox_projection(image.size, picture.size)
        frames["实际模型输入"] = input_stage(value, "yolo", picture, mapping)

    def capture_live_backend(predictor):
        # The predictor can copy/fuse the checkpoint model and reuse that copy.
        network = predictor.model.model
        handles.extend(add_hooks(network, YOLO_PLAN, frames))
        handles.append(network.register_forward_pre_hook(capture_input))

    detector.add_callback("on_predict_start", capture_live_backend)
    try:
        result, = detector.predict(image, imgsz=640, rect=False, conf=confidence, device="cpu",
                                   max_det=40, save=False, verbose=False)
    finally:
        detector.callbacks["on_predict_start"].remove(capture_live_backend)
        for handle in handles:
            handle.remove()
    if len(frames) != len(YOLO_PLAN) + 1:
        raise RuntimeError("YOLO feature capture is incomplete")
    boxes = [
        {"xyxy": [round(value, 2) for value in coordinates],
         "score": round(score, 6), "classId": int(class_id), "label": result.names[int(class_id)]}
        for coordinates, score, class_id in zip(result.boxes.xyxy.tolist(),
                                                  result.boxes.conf.tolist(), result.boxes.cls.tolist())
    ]
    return list(frames.values()), {"type": "detections", "boxes": boxes, "confidence": confidence}


def classifier_result(key, image):
    network = get_model(key)
    _, weights = CLASSIFIERS[key]
    preparation = weights.transforms(interpolation=vision.InterpolationMode.BICUBIC) if key == "vmamba" else weights.transforms()
    tensor = preparation(image).unsqueeze(0)
    resized = vision.resize(image, preparation.resize_size, interpolation=preparation.interpolation)
    actual_input = vision.center_crop(resized, preparation.crop_size)
    notice = f"短边缩放到 {preparation.resize_size[0]}，中心裁剪 {actual_input.width} × {actual_input.height}。"
    mapping = center_projection(resized.size, actual_input.size)
    frames = {"实际模型输入": input_stage(tensor, key, actual_input, mapping, notice)}
    plan = CLASSIFIER_PLANS[key]
    handles = add_hooks(network, plan, frames)

    if key == "vit":
        def capture_head(_module, args):
            frames["CLS 分类向量"] = activation(
                "CLS 分类向量", "从最后的序列取 CLS。把 768 个值排成网格显示，网格位置不对应图片像素。",
                args[0].detach(), "vector",
            )
        handles.append(network.heads.register_forward_pre_hook(capture_head))

    try:
        with torch.inference_mode():
            logits = network(tensor).softmax(dim=1)[0]
            scores, labels = logits.topk(5)
    finally:
        for handle in handles:
            handle.remove()
    if len(frames) != len(plan) + 1 + (key == "vit"):
        raise RuntimeError("Classifier feature capture is incomplete")
    predictions = [{"label": weights.meta["categories"][i], "score": round(score, 8)}
                   for score, i in zip(scores.tolist(), labels.tolist())]
    return list(frames.values()), {"type": "classification", "classes": predictions, "labelSet": "ImageNet-1K"}


INSTANCE_COLORS = [
    (31, 119, 235), (241, 118, 71), (36, 167, 113), (148, 103, 224),
    (212, 75, 147), (220, 171, 30), (39, 166, 181), (177, 88, 47),
]


def color_hex(rgb):
    return "#" + "".join(f"{component:02x}" for component in rgb)


def color_mask(active, color, alpha=180):
    opacity = Image.fromarray(np.where(active, alpha, 0).astype(np.uint8))
    opacity.thumbnail((640, 640), Image.Resampling.NEAREST)
    rgba = Image.new("RGBA", opacity.size, (*color, 0))
    rgba.putalpha(opacity)
    return rgba


def region_result(key, image, confidence):
    network = get_model(key)
    instance_segmentation = key == "maskrcnn"
    weights = MASK_WEIGHTS if instance_segmentation else FASTER_WEIGHTS
    plan = MASK_PLAN if instance_segmentation else FASTER_PLAN
    detection_image = image
    if instance_segmentation:
        # Torchvision pastes each mask back to the image supplied to the detector.
        # Bounding that image also bounds the size of every returned mask.
        detection_image = image.copy()
        detection_image.thumbnail((832, 832), Image.Resampling.LANCZOS)
    frames = {}
    handles = add_hooks(network, plan, frames)

    def capture_input(module, _args, output):
        images, _ = output
        height, width = images.image_sizes[0]
        value = images.tensors[0]
        mean = torch.tensor(module.image_mean)[:, None, None]
        std = torch.tensor(module.image_std)[:, None, None]
        picture = vision.to_pil_image((value * std + mean).clamp(0, 1))
        mapping = projection(width=picture.width / width, height=picture.height / height,
                             kind="pad" if picture.size != (width, height) else "full")
        frames["实际模型输入"] = input_stage(
            images.tensors, key, picture, mapping,
            f"保比例缩放到 {width} × {height}，在右侧或底部补齐网络张量。",
        )

    handles.append(network.transform.register_forward_hook(capture_input))
    try:
        detection, = network([weights.transforms()(detection_image)])
    finally:
        for handle in handles:
            handle.remove()
    if len(frames) != len(plan) + 1:
        raise RuntimeError("Region-based model feature capture is incomplete")
    scales = (image.width / detection_image.width, image.height / detection_image.height) * 2
    boxes = []
    layers = []
    for ordinal, (coords, score, index) in enumerate(zip(detection["boxes"].tolist(),
                                                        detection["scores"].tolist(),
                                                        detection["labels"].tolist())):
        if score < confidence:
            continue
        box = {"xyxy": [c * factor for c, factor in zip(coords, scales)], "score": score,
               "classId": index, "label": weights.meta["categories"][index]}
        if instance_segmentation:
            color = INSTANCE_COLORS[len(boxes) % len(INSTANCE_COLORS)]
            layer = color_mask(detection["masks"][ordinal, 0].numpy() >= .5, color, alpha=155)
            box.update({"color": color_hex(color), "mask": image_url(layer)})
            layers.append(layer)
        boxes.append(box)
    if instance_segmentation:
        overview = None
        if layers:
            merged = Image.new("RGBA", layers[0].size)
            for layer in reversed(layers):
                merged = Image.alpha_composite(merged, layer)
            overview = image_url(merged)
        return list(frames.values()), {"type": "instances", "boxes": boxes, "mask": overview,
                                        "confidence": confidence, "maskThreshold": .5}
    return list(frames.values()), {"type": "detections", "boxes": boxes[:40], "confidence": confidence}


def unet_result(image):
    network = get_model("unet")
    scale = min(.5, 832 / max(image.size))
    scale = max(scale, 16 / min(image.size))
    width, height = (max(16, round(n * scale)) for n in image.size)
    resized = vision.resize(image, [height, width], interpolation=vision.InterpolationMode.BICUBIC)
    value = vision.to_tensor(resized).unsqueeze(0)
    frames = {"实际模型输入": input_stage(
        value, "unet", resized, projection(),
        f"整图保比例缩放到 {width} × {height}。Carvana 权重用于车辆前景分割。",
    )}
    handles = add_hooks(network, UNET_PLAN, frames)
    try:
        foreground = network(value)[0].argmax(0).numpy() == 1
    finally:
        for handle in handles:
            handle.remove()
    if len(frames) != len(UNET_PLAN) + 1:
        raise RuntimeError("U-Net feature capture is incomplete")
    color = (31, 169, 149)
    proportion = float(foreground.mean())
    segments = [{"label": "车辆前景", "score": proportion, "color": color_hex(color)}] if proportion else []
    return list(frames.values()), {
        "type": "segmentation", "mask": image_url(color_mask(foreground, color)),
        "classes": segments, "domain": "Carvana 车辆前景权重",
        "note": "该权重面向车身抠图。在有多车、行人和复杂背景的街景上，前景范围可能偏大。",
    }


def deep_result(image):
    network = get_model("deeplab")
    preset = DEEPLAB_WEIGHTS.transforms()
    scale = min(520 / min(image.size), 960 / max(image.size))
    width, height = (max(1, round(n * scale)) for n in image.size)
    resized = vision.resize(image, [height, width], interpolation=preset.interpolation)
    value = vision.normalize(vision.to_tensor(resized), preset.mean, preset.std).unsqueeze(0)
    frames = {"实际模型输入": input_stage(
        value, "deeplab", resized, projection(), f"整图保比例缩放到 {width} × {height}，长边限制在 960。",
    )}
    handles = add_hooks(network, DEEP_PLAN, frames)
    try:
        classes = network(value)["out"][0].argmax(0).numpy()
    finally:
        for handle in handles:
            handle.remove()
    if len(frames) != len(DEEP_PLAN) + 1:
        raise RuntimeError("DeepLabV3 feature capture is incomplete")
    palette = np.array([
        (0, 0, 0), (59, 130, 246), (14, 169, 110), (237, 105, 91), (137, 102, 216),
        (255, 190, 77), (17, 169, 184), (216, 75, 153), (242, 146, 73), (81, 139, 235),
        (124, 201, 80), (184, 122, 220), (255, 127, 127), (51, 176, 137), (216, 196, 83),
        (239, 98, 128), (94, 202, 186), (190, 134, 75), (191, 93, 214), (250, 167, 92), (107, 157, 244),
    ], dtype=np.uint8)
    rgba = np.concatenate((palette[classes], np.where(classes[..., None] > 0, 190, 0).astype(np.uint8)), axis=2)
    mask = Image.fromarray(rgba)
    mask.thumbnail((640, 640), Image.Resampling.NEAREST)
    fractions = np.bincount(classes.flat, minlength=len(palette)) / classes.size
    categories = DEEPLAB_WEIGHTS.meta["categories"]
    segments = [
        {"label": categories[i], "score": float(fractions[i]),
         "color": "#" + "".join(format(v, "02x") for v in palette[i])}
        for i in np.argsort(-fractions) if i and fractions[i] > 0
    ]
    return list(frames.values()), {"type": "segmentation", "mask": image_url(mask),
                                   "classes": segments, "domain": "COCO 训练数据 · VOC 类别"}


def run_model(key, image, confidence):
    start = perf_counter()
    with torch.inference_mode():
        if key == "yolo":
            frames, output = yolo_result(image, confidence)
        elif key in ("faster", "maskrcnn"):
            frames, output = region_result(key, image, confidence)
        elif key == "deeplab":
            frames, output = deep_result(image)
        elif key == "unet":
            frames, output = unet_result(image)
        else:
            frames, output = classifier_result(key, image)
    outputs = {
        "detections": ("检测结果", "将检测框映回原图坐标。"),
        "classification": ("分类结果", "Softmax 后按分数排序，展示前 5 个类别。"),
        "segmentation": ("语义分割结果", "选择每个像素上分数最高的类别，将语义掩码对齐到原图。"),
        "instances": ("实例分割结果", "每个保留目标都有自己的边界框和独立像素掩码。"),
    }
    title, description = outputs[output["type"]]
    frames.append({
        "title": title,
        "description": description,
        "shape": None,
        "views": [],
        "kind": "result",
    })
    phases = [i if i >= 0 else len(frames) + i for i in SYNC_PHASES.get(key, [0, 1, 2, 3, 4, -1])]
    return {"type": "model", "id": key, "name": MODEL_INFO[key][0], "phases": phases,
            "frames": frames, "result": output, "seconds": round(perf_counter() - start, 2)}


class InferenceHandler(BaseHTTPRequestHandler):
    server_version = "NeuralNetworkLab"
    timeout = 25

    def local_host(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}",
        }

    def response_headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data: blob:; "
                         "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                         "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def json_response(self, status, data):
        payload = json.dumps(data, ensure_ascii=False).encode()
        self.response_headers(status, "application/json; charset=utf-8", len(payload))
        self.wfile.write(payload)

    def stream(self, event):
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
        self.wfile.flush()

    def do_GET(self):
        if not self.local_host():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        path = urlsplit(self.path).path
        if path == "/api/status":
            choices = [
                {"id": key, "name": name, "task": MODEL_TASKS.get(key, "分类"),
                 "ready": (WEIGHTS / filename).is_file(), "default": key in ENSEMBLE_DEFAULT}
                for key, (name, filename) in MODEL_INFO.items()
            ]
            missing = [entry["name"] for entry in choices if not entry["ready"]]
            self.json_response(HTTPStatus.OK, {"ready": len(missing) < len(choices), "missing": missing,
                                                "models": choices})
            return
        filename = path.removeprefix("/") or "inference.html"
        if filename not in STATIC:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        target = ROOT / filename
        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        data = target.read_bytes()
        self.response_headers(HTTPStatus.OK, content_type, len(data))
        self.wfile.write(data)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/infer":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        origin = self.headers.get("Origin")
        if not self.local_host() or (origin is not None and origin != "http://" + self.headers["Host"]):
            self.json_response(HTTPStatus.FORBIDDEN, {"message": "请从本机实验页提交图片。"})
            return
        if self.headers.get("Content-Type", "").split(";")[0] not in {
            "image/jpeg", "image/png", "image/webp", "application/octet-stream",
        }:
            self.json_response(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"message": "请选择 JPG、PNG 或 WebP 图片。"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            confidence = float(self.headers.get("X-Confidence-Threshold", ".25"))
            selected = list(dict.fromkeys(self.headers.get("X-Models", ",".join(ENSEMBLE_DEFAULT)).split(",")))
        except ValueError:
            self.json_response(HTTPStatus.BAD_REQUEST, {"message": "图片请求不完整。"})
            return
        if not (1 <= length <= MAX_BYTES):
            self.json_response(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"message": "图片需为 12 MB 以内的文件。"})
            return
        if not .05 <= confidence <= .95:
            self.json_response(HTTPStatus.BAD_REQUEST, {"message": "检测阈值应介于 0.05 和 0.95。"})
            return
        if not selected or any(key not in MODEL_INFO for key in selected):
            self.json_response(HTTPStatus.BAD_REQUEST, {"message": "请选择列表中的本机模型。"})
            return
        if any(not (WEIGHTS / MODEL_INFO[key][1]).is_file() for key in selected):
            self.json_response(HTTPStatus.SERVICE_UNAVAILABLE, {"message": "所选模型的本机权重尚未准备好。"})
            return
        if not INFERENCE_LOCK.acquire(blocking=False):
            self.json_response(HTTPStatus.TOO_MANY_REQUESTS, {"message": "本机正在处理另一张图片，请稍后重试。"})
            return
        try:
            try:
                image = load_image(self.rfile.read(length))
            except ValueError as error:
                self.json_response(HTTPStatus.BAD_REQUEST, {"message": str(error)})
                return
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                self.json_response(HTTPStatus.BAD_REQUEST, {"message": "无法读取图片，或图片像素数过大。"})
                return
            self.response_headers(HTTPStatus.OK, "application/x-ndjson; charset=utf-8")
            self.stream({"type": "image", "width": image.width, "height": image.height,
                         "preview": preview_image(image)})
            for key in selected:
                self.stream({"type": "start", "id": key})
                try:
                    event = run_model(key, image, confidence)
                except Exception as error:
                    self.log_error("%s failed: %r", key, error)
                    event = {"type": "error", "id": key,
                             "message": MODEL_INFO[key][0] + " 推理失败。可从本机服务日志查看详情。"}
                self.stream(event)
            self.stream({"type": "done"})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            INFERENCE_LOCK.release()


def main():
    parser = argparse.ArgumentParser(description="Neural Network Lab, loopback inference")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), InferenceHandler) as server:
        print(f"Neural Network Lab listening at http://127.0.0.1:{server.server_port}/inference.html", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
