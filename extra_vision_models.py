"""Local network builders for the released Carvana U-Net and VMamba-T weights."""

import torch
from torch import nn
from torch.nn import functional as F


class Convolutions(nn.Module):
    """Two spatial convolutions with batch normalization and ReLU."""

    def __init__(self, inputs, channels):
        super().__init__()
        layers = []
        for first in (inputs, channels):
            layers.extend((nn.Conv2d(first, channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True)))
        self.double_conv = nn.Sequential(*layers)

    def forward(self, value):
        return self.double_conv(value)


class Reduce(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), Convolutions(inputs, outputs))

    def forward(self, value):
        return self.maxpool_conv(value)


class Expand(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.up = nn.ConvTranspose2d(inputs, inputs // 2, 2, stride=2)
        self.conv = Convolutions(inputs, outputs)

    def forward(self, value, skip):
        value = self.up(value)
        height = skip.shape[-2] - value.shape[-2]
        width = skip.shape[-1] - value.shape[-1]
        value = F.pad(value, (width // 2, width - width // 2, height // 2, height - height // 2))
        return self.conv(torch.cat((skip, value), dim=1))


class MaskHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 2, 1)

    def forward(self, value):
        return self.conv(value)


class CarvanaUNet(nn.Module):
    """U-Net with the layer names and tensor shapes of milesial's Carvana checkpoint."""

    def __init__(self):
        super().__init__()
        self.inc = Convolutions(3, 64)
        self.down1 = Reduce(64, 128)
        self.down2 = Reduce(128, 256)
        self.down3 = Reduce(256, 512)
        self.down4 = Reduce(512, 1024)
        self.up1 = Expand(1024, 512)
        self.up2 = Expand(512, 256)
        self.up3 = Expand(256, 128)
        self.up4 = Expand(128, 64)
        self.outc = MaskHead(64)

    def forward(self, image):
        x1 = self.inc(image)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        decoded = self.up1(x5, x4)
        decoded = self.up2(decoded, x3)
        decoded = self.up3(decoded, x2)
        return self.outc(self.up4(decoded, x1))


def vmamba_tiny_cpu():
    from vendor import vmamba

    # The backend uses the reference scan with the same learned parameters.
    vmamba.WITH_SELECTIVESCAN_MAMBA = False
    return vmamba.VSSM(
        depths=[2, 2, 8, 2], dims=96, drop_path_rate=0.2,
        patch_size=4, in_chans=3, num_classes=1000,
        ssm_d_state=1, ssm_ratio=1.0, ssm_dt_rank="auto", ssm_act_layer="silu",
        ssm_conv=3, ssm_conv_bias=False, ssm_drop_rate=0.0,
        ssm_init="v0", forward_type="v05_noz",
        mlp_ratio=4.0, mlp_act_layer="gelu", mlp_drop_rate=0.0, gmlp=False,
        patch_norm=True, norm_layer="ln2d", downsample_version="v3", patchembed_version="v2",
        use_checkpoint=False, posembed=False, imgsize=224,
    )
