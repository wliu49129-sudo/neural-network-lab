# 神经网络实验室

在浏览器中学习神经网络，从卷积核、步长和填充到前向传播、反向传播与模型训练。课程包含交互计算、64 个视觉与大模型条目的时间线，以及可逐层查看的结构图。

图片实验支持 YOLO11n、ResNet-50、ViT-B/16、AlexNet、EfficientNet-B0、Swin-T、Faster R-CNN、DeepLabV3、U-Net、Mask R-CNN 和 VMamba-T。选中多个模型并上传同一张图片，即可同步播放各阶段特征，调节叠加热力图的透明度，并查看分类、检测或分割结果。

## 快速开始

打开[在线课程](https://wliu49129-sudo.github.io/neural-network-lab/)即可浏览课程、时间线和结构图。下载或克隆仓库后，也可以离线打开 `index.html`。

### 一键启动

下载 [Windows x64 启动包](https://github.com/wliu49129-sudo/neural-network-lab/releases/latest/download/Neural-Network-Lab-windows-x64.zip) 或 [Linux x64 启动包](https://github.com/wliu49129-sudo/neural-network-lab/releases/latest/download/Neural-Network-Lab-linux-x64.tar.gz)。完整解压后，双击 `Start-Neural-Network-Lab.exe`（Windows）或 `Start-Neural-Network-Lab`（Linux）。默认浏览器会打开进度页，环境和模型准备好后自动进入图片实验。保留解压目录即可复用已下载的文件。

### 手动安装

如果使用源码，请准备 Python 3.11 或 3.12，在项目目录执行下列命令。建议先创建并激活虚拟环境。

[本机图片推理指南](https://wliu49129-sudo.github.io/neural-network-lab/inference-setup.html)提供 Windows、Linux 和 macOS 的分系统步骤。下面是 Windows 和 Linux 的通用安装命令。

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.4.216 pillow numpy
python prepare_weights.py
python inference_server.py
```

服务启动后，打开[课程首页](http://127.0.0.1:8765/index.html)或直接进入[图片推理实验](http://127.0.0.1:8765/inference.html)。也可以点击「使用公交车示例」试跑。首次下载的 11 个模型权重共约 1.3 GiB，保存在 `.inference-cache/weights`。图片和中间特征在本机内存中处理。

模型输入尺寸、热力图含义和输出类型见[推理实验说明](inference-setup.md)。

## 来源

- 公交车示例图来自 [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg)。
- VMamba 的实现来源和适配说明见 [vendor/vmamba.py](vendor/vmamba.py)，MIT 许可见 [vendor/VMamba-LICENSE.txt](vendor/VMamba-LICENSE.txt)。
- 权重由 [prepare_weights.py](prepare_weights.py) 从各项目的发布地址下载。
