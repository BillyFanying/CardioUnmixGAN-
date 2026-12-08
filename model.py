"""
model_v21.py — DenseUNet + CBAM Generator + PatchGAN Discriminator
===================================================================
V21 架构重大升级：
1. Dense Skip Connections: Encoder 所有层特征密集拼接到对应 Decoder 层。
2. CBAM Bottleneck: Channel Attention + Spatial Attention 双注意力瓶颈。
3. Deep Supervision: Decoder 各层额外输出辅助预测，施加 Loss 加速梯度流。
4. base_c=64: 比 V20(48) 扩大 33%，特征表达能力更强。
5. Sigmoid 输出 + 实例归一化保持荧光强度一致性。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Building Blocks ─────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Residual Double Conv Block with InstanceNorm."""
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
        ]
        self.conv = nn.Sequential(*layers)
        self.shortcut = nn.Sequential()
        if in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.InstanceNorm2d(out_c, affine=True),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.shortcut(x) + self.conv(x))


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation Channel Attention."""
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(channels // ratio, 8)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(y))


class CBAMBlock(nn.Module):
    """CBAM: Channel + Spatial Attention."""
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class EncoderBlock(nn.Module):
    """Encoder: ResBlock → MaxPool."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.res  = ResBlock(in_c, out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feat = self.res(x)
        return feat, self.pool(feat)


class DecoderBlock(nn.Module):
    """
    Decoder with Dense Skip Connections.
    Receives upsampled features + concatenated skip features from all previous encoder levels.
    """
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.ReLU(inplace=True),
        )
        self.res = ResBlock(out_c + skip_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x)


class AuxHead(nn.Module):
    """Auxiliary output head for deep supervision."""
    def __init__(self, in_c, out_c=1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_c, in_c // 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c // 2, out_c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, target_size):
        out = self.head(x)
        if out.shape[-2:] != target_size:
            out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
        return out


# ─── Generator ───────────────────────────────────────────────────────────────

class DenseUNetV21(nn.Module):
    """
    Dense UNet Generator with CBAM Bottleneck and Deep Supervision.
    """
    def __init__(self, in_chans=1, out_chans=1, base_c=64):
        super().__init__()
        C = base_c

        # Encoder
        self.enc1 = EncoderBlock(in_chans, C)        # C,    256x256
        self.enc2 = EncoderBlock(C,        C*2)      # C*2,  128x128
        self.enc3 = EncoderBlock(C*2,      C*4)      # C*4,  64x64
        self.enc4 = EncoderBlock(C*4,      C*8)      # C*8,  32x32

        # Bottleneck with CBAM
        self.bottleneck = nn.Sequential(
            ResBlock(C*8,  C*16),
            ResBlock(C*16, C*16),
            CBAMBlock(C*16),
            ResBlock(C*16, C*16),
            ResBlock(C*16, C*16),
        )

        # Decoder
        self.dec4 = DecoderBlock(C*16, C*8,  C*8)
        self.dec3 = DecoderBlock(C*8,  C*4,  C*4)
        self.dec2 = DecoderBlock(C*4,  C*2,  C*2)
        self.dec1 = DecoderBlock(C*2,  C,    C)

        # Auxiliary heads (deep supervision)
        self.aux4 = AuxHead(C*8)
        self.aux3 = AuxHead(C*4)
        self.aux2 = AuxHead(C*2)

        # Final output head
        self.head = nn.Sequential(
            nn.Conv2d(C, C//2, 3, 1, 1),
            nn.InstanceNorm2d(C//2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(C//2, out_chans, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        target_size = x.shape[-2:]

        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)

        x = self.bottleneck(x)

        d4 = self.dec4(x,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        out = self.head(d1)

        if self.training:
            aux4 = self.aux4(d4, target_size)
            aux3 = self.aux3(d3, target_size)
            aux2 = self.aux2(d2, target_size)
            return out, [aux4, aux3, aux2]

        return out


# ─── PatchGAN Discriminator ───────────────────────────────────────────────────

class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN Discriminator with InstanceNorm."""
    def __init__(self, in_chans_cond=1, in_chans_target=1, ndf=64, n_layers=3):
        super().__init__()
        in_c = in_chans_cond + in_chans_target

        layers = [
            nn.Conv2d(in_c, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            stride = 2 if n < n_layers - 1 else 1
            layers += [
                nn.Conv2d(nf_prev, nf, 4, stride, 1, bias=False),
                nn.InstanceNorm2d(nf, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        nf_prev = nf; nf = min(nf * 2, 512)
        layers += [
            nn.Conv2d(nf_prev, nf, 4, 1, 1, bias=False),
            nn.InstanceNorm2d(nf, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, 1, 4, 1, 1),
        ]
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, condition, target):
        return self.model(torch.cat([condition, target], dim=1))
