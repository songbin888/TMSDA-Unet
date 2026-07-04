from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSDA(nn.Module):
    """
    Multi-Scale Depthwise Attention.

    多尺度深度卷积注意力模块：
    - 使用 3x3、5x5、7x7 深度卷积分支提取多尺度局部特征
    - 使用空洞深度卷积扩大感受野
    - 使用可学习权重 alpha 自适应融合多尺度特征
    """

    def __init__(self, dim, kernel_size=3, dilation=1):
        super().__init__()

        self.conv = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim
        )

        auto_padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2

        self.dilated_conv = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=auto_padding,
            groups=dim,
            dilation=dilation
        )

        self.branch3x3 = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim
        )

        self.branch5x5 = nn.Conv2d(
            dim,
            dim,
            kernel_size=5,
            padding=2,
            groups=dim
        )

        self.branch7x7 = nn.Conv2d(
            dim,
            dim,
            kernel_size=7,
            padding=3,
            groups=dim
        )

        self.alpha1 = nn.Parameter(torch.tensor(1.0))
        self.alpha2 = nn.Parameter(torch.tensor(1.0))
        self.alpha3 = nn.Parameter(torch.tensor(1.0))

        self.proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1
        )

    def forward(self, x):
        shortcut = x

        attn = self.conv(x)

        dilated_feat = self.dilated_conv(attn)

        feat3 = self.branch3x3(attn)
        feat5 = self.branch5x5(attn)
        feat7 = self.branch7x7(attn)

        attn = (
            attn
            + dilated_feat
            + self.alpha1 * feat3
            + self.alpha2 * feat5
            + self.alpha3 * feat7
        )

        attn = self.proj(attn)

        return attn * shortcut


class MSDAttention(nn.Module):
    """
    Multi-Scale Depthwise Attention Module.
    """

    def __init__(self, d_model, dilation=1):
        super().__init__()

        self.d_model = d_model

        self.proj_in = nn.Conv2d(
            d_model,
            d_model,
            kernel_size=1
        )

        self.act = nn.GELU()

        self.msda = MSDA(
            d_model,
            dilation=dilation
        )

        self.proj_out = nn.Conv2d(
            d_model,
            d_model,
            kernel_size=1
        )

    def forward(self, x):
        x = self.proj_in(x)
        x = self.act(x)
        x = self.msda(x)
        x = self.proj_out(x)

        return x


class ConvFFN(nn.Module):
    """
    Convolutional Feed-Forward Network.
    """

    def __init__(self, d_model):
        super().__init__()

        hidden_dim = d_model * 4

        self.conv1 = nn.Conv2d(
            d_model,
            hidden_dim,
            kernel_size=1
        )

        self.dwconv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim
        )

        self.act = nn.GELU()

        self.conv2 = nn.Conv2d(
            hidden_dim,
            d_model,
            kernel_size=1
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.conv2(x)

        return x


class MSDABlock(nn.Module):
    """
    Multi-Scale Depthwise Attention Block.
    """

    def __init__(self, dim, dilation=1):
        super(MSDABlock, self).__init__()

        self.bn1 = nn.BatchNorm2d(dim)
        self.attn = MSDAttention(
            dim,
            dilation=dilation
        )

        self.bn2 = nn.BatchNorm2d(dim)
        self.ffn = ConvFFN(dim)

        self.act = nn.GELU()

    def forward(self, x):
        shortcut = x

        x = self.bn1(x)
        x = self.attn(x)

        x = self.bn2(x)
        x = self.ffn(x)

        x = x + shortcut
        x = self.act(x)

        return x


class EncoderBlock(nn.Sequential):
    """
    Encoder block with downsampling and MSDA blocks.
    """

    def __init__(self, in_channels, out_channels, layer_num=1, dilation=1):
        layers = nn.ModuleList()

        for _ in range(layer_num):
            layers.append(
                MSDABlock(
                    out_channels,
                    dilation=dilation
                )
            )

        super(EncoderBlock, self).__init__(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=2,
                stride=2
            ),
            *layers
        )


class SpatialAttention(nn.Module):
    """
    Spatial attention for skip connection enhancement.
    """

    def __init__(self, dim):
        super(SpatialAttention, self).__init__()

        self.squeeze = nn.Conv2d(
            dim,
            1,
            kernel_size=1,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        z = self.squeeze(x)
        z = self.sigmoid(z)

        return x * z


class ChannelAttention(nn.Module):
    """
    Channel attention for skip connection enhancement.
    """

    def __init__(self, dim, reduction=4):
        super(ChannelAttention, self).__init__()

        hidden_dim = max(dim // reduction, 1)

        self.global_avgpool = nn.AdaptiveAvgPool2d(1)

        self.conv1 = nn.Conv2d(
            dim,
            hidden_dim,
            kernel_size=1,
            stride=1
        )

        self.conv2 = nn.Conv2d(
            hidden_dim,
            dim,
            kernel_size=1,
            stride=1
        )

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        z = self.global_avgpool(x)
        z = self.relu(self.conv1(z))
        z = self.sigmoid(self.conv2(z))

        return x * z

class GuidedChannelSpatialSkipAttention(nn.Module):
    """
    Channel attention + decoder-guided spatial attention for skip connection.
    """

    def __init__(self, skip_channels, gate_channels, reduction=4, inter_channels=None):
        super(GuidedChannelSpatialSkipAttention, self).__init__()

        if inter_channels is None:
            inter_channels = max(skip_channels // 2, 1)

        hidden_dim = max(skip_channels // reduction, 1)

        # 通道注意力：增强重要通道
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                skip_channels,
                hidden_dim,
                kernel_size=1,
                bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_dim,
                skip_channels,
                kernel_size=1,
                bias=False
            ),
            nn.Sigmoid()
        )

        # 解码器引导的空间注意力
        self.skip_proj = nn.Sequential(
            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.gate_proj = nn.Sequential(
            nn.Conv2d(
                gate_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                bias=True
            ),
            nn.Sigmoid()
        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, skip, gate):
        # 通道增强
        ca = self.channel_attn(skip)
        skip_ca = skip * ca

        # 解码器引导空间增强
        skip_feat = self.skip_proj(skip_ca)
        gate_feat = self.gate_proj(gate)

        sa = self.act(skip_feat + gate_feat)
        sa = self.spatial_attn(sa)

        # 残差增强
        out = skip * (1.0 + ca) * (1.0 + sa)

        return out

class DecoderBlock(nn.Module):
    """
    Decoder block with upsampling, decoder-guided skip attention,
    and MSDA feature refinement.
    """

    def __init__(self, in_channels, out_channels, bilinear=True, layer_num=1):
        super(DecoderBlock, self).__init__()

        skip_channels = in_channels // 2

        self.norm = nn.BatchNorm2d(skip_channels)

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=True
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2
            )

        layers = nn.ModuleList()

        for _ in range(layer_num):
            layers.append(MSDABlock(out_channels))

        self.conv = nn.Sequential(*layers)

        # 新增：解码器引导的跳跃连接注意力
        self.skip_attn = GuidedChannelSpatialSkipAttention(
            skip_channels=skip_channels,
            gate_channels=skip_channels,
            reduction=4
        )

        self.fusion_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        x1: 解码器上一层特征，需要上采样
        x2: 编码器对应层的 skip 特征
        """

        x1 = self.norm(x1)
        x1 = self.up(x1)

        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(
            x1,
            [
                diff_x // 2,
                diff_x - diff_x // 2,
                diff_y // 2,
                diff_y - diff_y // 2,
            ]
        )

        # 使用解码器特征 x1 引导编码器 skip 特征 x2
        x2 = self.skip_attn(x2, x1)

        x = torch.cat([x2, x1], dim=1)
        x = self.fusion_conv(x)
        x = self.conv(x)

        return x

# class DecoderBlock(nn.Module):
#     """
#     Decoder block with upsampling, attention-enhanced skip connection,
#     and MSDA feature refinement.
#     """
#
#     def __init__(self, in_channels, out_channels, bilinear=True, layer_num=1):
#         super(DecoderBlock, self).__init__()
#
#         skip_channels = in_channels // 2
#
#         self.norm = nn.BatchNorm2d(skip_channels)
#
#         if bilinear:
#             self.up = nn.Upsample(
#                 scale_factor=2,
#                 mode="bilinear",
#                 align_corners=True
#             )
#         else:
#             self.up = nn.ConvTranspose2d(
#                 in_channels,
#                 in_channels // 2,
#                 kernel_size=2,
#                 stride=2
#             )
#
#         layers = nn.ModuleList()
#
#         for _ in range(layer_num):
#             layers.append(MSDABlock(out_channels))
#
#         self.conv = nn.Sequential(*layers)
#
#         self.spatial_attn = SpatialAttention(skip_channels)
#         self.channel_attn = ChannelAttention(
#             skip_channels,
#             reduction=4
#         )
#
#         self.fusion_conv = nn.Conv2d(
#             in_channels,
#             out_channels,
#             kernel_size=1
#         )
#
#     def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
#         x1 = self.norm(x1)
#         x1 = self.up(x1)
#
#         diff_y = x2.size()[2] - x1.size()[2]
#         diff_x = x2.size()[3] - x1.size()[3]
#
#         x1 = F.pad(
#             x1,
#             [
#                 diff_x // 2,
#                 diff_x - diff_x // 2,
#                 diff_y // 2,
#                 diff_y - diff_y // 2,
#             ]
#         )
#
#         spatial_feat = self.spatial_attn(x2)
#         channel_feat = self.channel_attn(x2)
#
#         x2 = x2 + spatial_feat * channel_feat
#
#         x = torch.cat([x2, x1], dim=1)
#         x = self.fusion_conv(x)
#         x = self.conv(x)
#
#         return x


class SegHead(nn.Sequential):
    """
    Segmentation prediction head.
    """

    def __init__(self, in_channels, num_classes):
        super(SegHead, self).__init__(
            nn.Conv2d(
                in_channels,
                num_classes,
                kernel_size=1
            )
        )


class TopologyHead(nn.Module):
    """
    Topology-aware auxiliary head.

    该模块用于预测中心线/拓扑结构监督图。
    输出通道数默认为 1，适合二值中心线监督。
    """

    def __init__(self, in_channels, out_channels=1):
        super(TopologyHead, self).__init__()

        self.head = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect"
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        )

    def forward(self, x):
        return self.head(x)


class TopologyGate(nn.Module):
    """
    Topology-aware feature gate.

    该模块生成拓扑引导权重，用于增强解码器末端特征。
    """

    def __init__(self, channels):
        super(TopologyGate, self).__init__()

        self.gate = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect"
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.gate(x)


class TMSDA_Unet(nn.Module):
    """
    Topology-Aware MSDA-UNet.

    在 MSDA-UNet 的基础上加入拓扑结构分支：
    1. centerline_head：预测中心线/拓扑监督图
    2. centerline_gate：生成拓扑引导权重，增强分割特征

    输出：
    {
        "out": logits,
        "centerline": centerline_logits
    }
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        bilinear: bool = True,
        base_c: int = 32,
        topology_channels: int = 1
    ):
        super(TMSDA_Unet, self).__init__()

        self.in_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_c,
                kernel_size=3,
                padding=1,
                padding_mode="reflect"
            ),
            nn.BatchNorm2d(base_c),
            nn.GELU(),
            MSDABlock(base_c)
        )

        self.down1 = EncoderBlock(
            base_c,
            base_c * 2,
            dilation=1
        )

        self.down2 = EncoderBlock(
            base_c * 2,
            base_c * 4,
            dilation=1
        )

        self.down3 = EncoderBlock(
            base_c * 4,
            base_c * 8,
            dilation=3
        )

        factor = 2 if bilinear else 1

        self.down4 = EncoderBlock(
            base_c * 8,
            base_c * 16 // factor,
            dilation=5
        )

        self.up1 = DecoderBlock(
            base_c * 16,
            base_c * 8 // factor,
            bilinear=bilinear
        )

        self.up2 = DecoderBlock(
            base_c * 8,
            base_c * 4 // factor,
            bilinear=bilinear
        )

        self.up3 = DecoderBlock(
            base_c * 4,
            base_c * 2 // factor,
            bilinear=bilinear
        )

        self.up4 = DecoderBlock(
            base_c * 2,
            base_c,
            bilinear=bilinear
        )

        self.centerline_gate = TopologyGate(base_c)

        self.centerline_head = TopologyHead(
            in_channels=base_c,
            out_channels=topology_channels
        )

        self.out_conv = SegHead(
            base_c,
            num_classes
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)

        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        centerline_logits = self.centerline_head(x)

        topology_weight = self.centerline_gate(x)
        x = x * (1 + topology_weight)

        logits = self.out_conv(x)

        return {
            "out": logits,
            "centerline": centerline_logits
        }


if __name__ == "__main__":
    from thop import profile

    model = TMSDA_Unet(
        in_channels=3,
        num_classes=2,
        base_c=32,
        topology_channels=1
    ).to("cpu")

    input_tensor = torch.randn(1, 3, 512, 512).to("cpu")

    outputs = model(input_tensor)

    print("Segmentation output shape:", outputs["out"].shape)
    print("Centerline output shape:", outputs["centerline"].shape)

    flops, params = profile(model, inputs=(input_tensor,))

    print("FLOPs = " + str(flops / 1000 ** 3) + "G")
    print("Params = " + str(params / 1000 ** 2) + "M")