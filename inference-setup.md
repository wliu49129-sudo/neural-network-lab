# 真实图片推理实验

在本机运行 YOLO11n、ResNet-50、ViT-B/16、AlexNet、EfficientNet-B0、Swin-T、Faster R-CNN、DeepLabV3、U-Net、Mask R-CNN 和 VMamba-T。网页由只绑定 `127.0.0.1` 的 Python 服务提供。上传的图片和中间特征只保留在进程和浏览器内存中。

## 启动

请按 [README](README.md#快速开始) 安装依赖和下载权重，然后运行 `python inference_server.py`。启动后打开[本机实验](http://127.0.0.1:8765/inference.html)。

## 如何看中间结果

- 同步播放用六个功能阶段对齐不同网络。在每张卡片上可以深入查看代表层或回到单模型完整阶段。
- YOLO 保比例调整后填充到 640 × 640，分类模型先缩放再中心裁剪到 224 × 224。叠加时按实际缩放、裁剪和填充参数将热力图映回原图。
- 颜色展示真实激活。默认是同一位置各维的绝对值平均，也可切换到三个按空间标准差选出的单通道。每张图独立缩放，适合比较响应位置。
- ViT 将 196 个图像 token 排回 14 × 14 网格。CLS 向量单独展示。热力图表达激活幅值或符号，并非某一类别的归因结果。
- YOLO11n 和 Faster R-CNN 输出检测框。DeepLabV3 输出语义掩码。分类模型输出 ImageNet-1K 的整图 Top 5。
- U-Net 输出车辆前景与背景。Carvana 权重适合车身抠图，复杂街景可能有大面积误分。 [Carvana U-Net 参考实现与权重](https://github.com/milesial/Pytorch-UNet)
- Mask R-CNN 为同类目标也分别输出实例掩码。使用 COCO V1，掩码像素阈值为 0.5，实例筛选沿用界面上的检测分数阈值。 [Torchvision 权重说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html)
- VMamba-T 使用 ImageNet-1K 的 s1l8 分类权重。CPU 端运行原实现自带的 PyTorch 选择性状态扫描，并可查看 SS2D 输出。引入的实现、修订号和 MIT 许可均保存在 `vendor` 目录。 [VMamba 官方项目](https://github.com/MzeroMiko/VMamba)
- 64 个条目的架构对比页也能从模型时间线离线打开。可从已有权重的条目跳转到本机推理。
