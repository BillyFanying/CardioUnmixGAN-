"""
losses_v21.py — Advanced Multi-Scale Loss for High-Detail Mitochondria (V21)
=============================================================================
V21 损失函数重大升级：
1. Focal-FG-L1: fg_alpha=8 (vs V20 alpha=4) + Focal gamma=2，极致聚焦线粒体高亮像素。
2. Multi-Scale SSIM: 3种窗口大小(5/7/11) 同时约束不同尺度线粒体结构。
3. Combined Gradient Loss: Sobel + Laplacian 双算子，捕获边缘和细节。
4. VGG Perceptual Loss: relu1/relu2/relu3 三层特征感知约束。
5. LSGAN: 对抗训练增强荧光纹理逼真度。
6. Deep Supervision: 辅助输出与 GT 对齐，加速梯度反向传播。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Focal-FG-L1 Loss ────────────────────────────────────────────────────────

class FocalFGLoss(nn.Module):
    """
    Focal Foreground-Weighted L1:
      weight = (1 + fg_alpha * target) * (1 + gamma * |pred - target|)
    Double emphasis on both: (1) bright mitochondria pixels AND (2) hard-to-predict pixels.
    """
    def __init__(self, fg_alpha=8.0, gamma=2.0):
        super().__init__()
        self.fg_alpha = fg_alpha
        self.gamma = gamma

    def forward(self, pred, target):
        abs_err = torch.abs(pred - target)
        fg_weight = 1.0 + self.fg_alpha * target.detach()
        focal_weight = (1.0 + self.gamma * abs_err.detach())
        loss = abs_err * fg_weight * focal_weight
        return loss.mean()


# ─── Multi-Scale SSIM ────────────────────────────────────────────────────────

def _gaussian_window(size, sigma, device, channels=1):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    w2d = g.outer(g)
    return w2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, -1, -1).contiguous()


def _ssim_value(pred, target, window_size=11, sigma=1.5, C1=1e-4, C2=9e-4):
    pred   = pred.float()
    target = target.float()
    C = pred.shape[1]
    pad = window_size // 2
    w = _gaussian_window(window_size, sigma, pred.device, C)

    mu1  = F.conv2d(pred,   w, padding=pad, groups=C)
    mu2  = F.conv2d(target, w, padding=pad, groups=C)
    mu12 = mu1 * mu2

    s1  = F.relu(F.conv2d(pred   * pred,   w, padding=pad, groups=C) - mu1**2)
    s2  = F.relu(F.conv2d(target * target, w, padding=pad, groups=C) - mu2**2)
    s12 = F.conv2d(pred * target, w, padding=pad, groups=C) - mu12

    num = (2 * mu12 + C1) * (2 * s12 + C2)
    den = (mu1**2 + mu2**2 + C1) * (s1 + s2 + C2)
    return (num / den).mean()


class MultiScaleSSIMLoss(nn.Module):
    """SSIM computed at 3 window sizes: 5, 7, 11 and averaged."""
    def __init__(self, windows=(5, 7, 11)):
        super().__init__()
        self.windows = windows

    def forward(self, pred, target):
        losses = []
        for ws in self.windows:
            losses.append(1.0 - _ssim_value(pred, target, window_size=ws))
        return sum(losses) / len(losses)


# ─── Combined Gradient Loss (Sobel + Laplacian) ───────────────────────────────

class CombinedGradLoss(nn.Module):
    """
    Penalizes: Sobel gradient magnitude diff + Laplacian diff.
    Captures both directional edges (Sobel) and fine texture/points (Laplacian).
    """
    def __init__(self):
        super().__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1,1,3,3)
        kernel_y = torch.tensor([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]], dtype=torch.float32).view(1,1,3,3)
        lap_k    = torch.tensor([[ 0,-1, 0], [-1, 4,-1], [ 0,-1, 0]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('kx', kernel_x)
        self.register_buffer('ky', kernel_y)
        self.register_buffer('kl', lap_k)

    def forward(self, pred, target):
        # Sobel
        px = F.conv2d(pred,   self.kx, padding=1)
        py = F.conv2d(pred,   self.ky, padding=1)
        tx = F.conv2d(target, self.kx, padding=1)
        ty = F.conv2d(target, self.ky, padding=1)
        gp = torch.sqrt(px**2 + py**2 + 1e-4)
        gt = torch.sqrt(tx**2 + ty**2 + 1e-4)
        sobel_loss = F.l1_loss(gp, gt)

        # Laplacian
        lp = F.conv2d(pred,   self.kl, padding=1)
        lt = F.conv2d(target, self.kl, padding=1)
        lap_loss = F.l1_loss(lp, lt)

        return sobel_loss + 0.5 * lap_loss


# ─── VGG Perceptual Loss ──────────────────────────────────────────────────────

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.active = False
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
            for m in vgg.modules():
                if isinstance(m, nn.ReLU):
                    m.inplace = False
            self.slice1 = nn.Sequential(*[vgg[x] for x in range(4)])
            self.slice2 = nn.Sequential(*[vgg[x] for x in range(4, 9)])
            self.slice3 = nn.Sequential(*[vgg[x] for x in range(9, 16)])
            for p in self.parameters():
                p.requires_grad = False
            self.active = True
        except Exception as e:
            print(f"[LossesV21 WARNING] VGG load failed ({e}). VGG loss disabled.")

    def forward(self, pred, target):
        if not self.active:
            return torch.tensor(0.0, device=pred.device)
        p3 = pred.repeat(1, 3, 1, 1)
        t3 = target.repeat(1, 3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1,3,1,1)
        p3 = (p3 - mean) / std
        t3 = (t3 - mean) / std
        h_p1 = self.slice1(p3); h_t1 = self.slice1(t3)
        h_p2 = self.slice2(h_p1); h_t2 = self.slice2(h_t1)
        h_p3 = self.slice3(h_p2); h_t3 = self.slice3(h_t2)
        return (F.l1_loss(h_p1, h_t1) +
                F.l1_loss(h_p2, h_t2) +
                F.l1_loss(h_p3, h_t3))


# ─── GAN Loss (LSGAN) ─────────────────────────────────────────────────────────

class GANLoss(nn.Module):
    def __init__(self, mode='lsgan'):
        super().__init__()
        self.loss = nn.MSELoss() if mode == 'lsgan' else nn.BCEWithLogitsLoss()

    def forward(self, pred, is_real: bool):
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.loss(pred, target)


# ─── Combined Generator Loss (V21) ────────────────────────────────────────────

class GeneratorLossV21(nn.Module):
    """
    V21 Generator Composite Loss:
    total = w_l1*FocalFGL1 + w_ssim*MultiScaleSSIM + w_grad*CombinedGrad
            + w_vgg*VGG + w_adv*GAN + w_aux*AuxLoss
    """
    def __init__(self, w_l1=120.0, w_ssim=15.0, w_grad=15.0, w_vgg=8.0,
                 w_adv=1.0, w_aux=5.0, fg_alpha=8.0, gamma=2.0):
        super().__init__()
        self.w_l1   = w_l1
        self.w_ssim = w_ssim
        self.w_grad = w_grad
        self.w_vgg  = w_vgg
        self.w_adv  = w_adv
        self.w_aux  = w_aux

        self.fg_l1 = FocalFGLoss(fg_alpha=fg_alpha, gamma=gamma)
        self.ssim  = MultiScaleSSIMLoss()
        self.grad  = CombinedGradLoss()
        self.vgg   = VGGPerceptualLoss()
        self.gan   = GANLoss(mode='lsgan')

    def forward(self, pred, target, d_fake=None, aux_preds=None):
        p = pred.float()
        t = target.float()

        l_l1   = self.fg_l1(p, t)
        l_ssim = self.ssim(p, t)
        l_grad = self.grad(p, t)
        l_vgg  = self.vgg(p, t)

        total = (self.w_l1   * l_l1 +
                 self.w_ssim * l_ssim +
                 self.w_grad * l_grad +
                 self.w_vgg  * l_vgg)

        # Deep supervision
        l_aux = torch.tensor(0.0, device=pred.device)
        if aux_preds is not None:
            for aux in aux_preds:
                l_aux = l_aux + F.l1_loss(aux.float(), t)
            l_aux = l_aux / len(aux_preds)
            total = total + self.w_aux * l_aux

        # Adversarial
        if d_fake is not None:
            l_adv = self.gan(d_fake, is_real=True)
            total = total + self.w_adv * l_adv
        else:
            l_adv = torch.tensor(0.0, device=pred.device)

        losses = {
            'total': total, 'l1': l_l1, 'ssim': l_ssim,
            'grad': l_grad, 'vgg': l_vgg, 'adv': l_adv, 'aux': l_aux,
        }
        return total, losses
