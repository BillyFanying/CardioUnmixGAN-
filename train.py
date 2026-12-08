"""
train_v21.py — DenseUNet + Multi-Scale Loss + Deep Supervision Training (V21)
==============================================================================
V21 训练重大升级：
1. 512x512 高分辨率输入 (vs V20 256x256)
2. DenseUNet + CBAM Bottleneck + Deep Supervision
3. Focal-FG-L1 (fg_alpha=8) + Multi-Scale SSIM + Laplacian+Sobel + VGG + LSGAN
4. 300 Epoch, AdamW, Gradient Clipping
5. Warmup 40 epoch (延长避免 GAN 过早干扰)
"""

import argparse, os, sys, math, time, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_v21 import MitoDatasetV21
from model_v21   import DenseUNetV21, PatchGANDiscriminator
from losses_v21  import GeneratorLossV21, GANLoss


# ─── Metrics ─────────────────────────────────────────────────────────────────

def gaussian_window(sz, sigma, device):
    coords = torch.arange(sz, dtype=torch.float32, device=device) - sz // 2
    g = torch.exp(-coords**2 / (2 * sigma**2))
    g /= g.sum()
    return g.outer(g).unsqueeze(0).unsqueeze(0)


def compute_ssim(pred, target, window_size=11):
    pred   = pred.float().clamp(0, 1)
    target = target.float().clamp(0, 1)
    device = pred.device
    C1, C2 = 0.01**2, 0.03**2
    w   = gaussian_window(window_size, 1.5, device).expand(pred.shape[1], 1, -1, -1)
    pad = window_size // 2
    mu1 = nn.functional.conv2d(pred,   w, padding=pad, groups=pred.shape[1])
    mu2 = nn.functional.conv2d(target, w, padding=pad, groups=target.shape[1])
    mu1_sq, mu2_sq, mu12 = mu1**2, mu2**2, mu1*mu2
    s1  = nn.functional.conv2d(pred*pred,     w, padding=pad, groups=pred.shape[1]) - mu1_sq
    s2  = nn.functional.conv2d(target*target, w, padding=pad, groups=target.shape[1]) - mu2_sq
    s12 = nn.functional.conv2d(pred*target,   w, padding=pad, groups=pred.shape[1]) - mu12
    num = (2*mu12 + C1) * (2*s12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)
    return (num / den).mean().item()


def compute_psnr(pred, target):
    mse = ((pred.float().clamp(0,1) - target.float().clamp(0,1))**2).mean().item()
    return 10 * math.log10(1.0 / (mse + 1e-10))


# ─── Visualization ───────────────────────────────────────────────────────────

def save_viz(tidt, gt, pred, epoch, out_dir, n_rows=4):
    os.makedirs(out_dir, exist_ok=True)
    B = min(tidt.shape[0], n_rows)
    fig, axes = plt.subplots(B, 4, figsize=(16, 4*B))
    fig.suptitle(f"V21 DenseUNet — Epoch {epoch:04d}", fontsize=12, color='white')
    fig.patch.set_facecolor('black')
    if B == 1:
        axes = axes[None]

    col_titles = ['TIDT Input', 'GT TxRed', f'Pred (Ep{epoch})', 'Residual (GT-Pred)']
    for ci, t in enumerate(col_titles):
        axes[0][ci].set_title(t, color='white', fontsize=9)

    for r in range(B):
        inp = tidt[r, 0].cpu().numpy().astype(np.float32)
        g   = np.clip(gt[r, 0].cpu().numpy().astype(np.float32), 0, 1)
        p   = np.clip(pred[r, 0].cpu().numpy().astype(np.float32), 0, 1)
        res = g - p

        axes[r][0].imshow(inp, cmap='gray', vmin=0, vmax=1)
        axes[r][1].imshow(g,   cmap='gray', vmin=0, vmax=1)
        axes[r][2].imshow(p,   cmap='gray', vmin=0, vmax=1)
        axes[r][3].imshow(res, cmap='RdBu_r', vmin=-0.5, vmax=0.5)

        axes[r][2].text(2, 16, f'mean={p.mean():.3f}', color='yellow', fontsize=7)
        axes[r][1].text(2, 16, f'mean={g.mean():.3f}', color='cyan',   fontsize=7)

        for c in range(4):
            axes[r][c].axis('off')
            axes[r][c].set_facecolor('black')

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'epoch_{epoch:04d}.png'),
                dpi=120, bbox_inches='tight', facecolor='black')
    plt.close(fig)


# ─── Arguments ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',   default=r'G:\wenwen\心肌细胞无标记\DataProcessing\Final_data_train_adaptive_processed')
    p.add_argument('--out_dir',    default=r'G:\wenwen\心肌细胞无标记\DataProcessing\code_umixing_v21')
    p.add_argument('--device',     default='cuda:0')
    p.add_argument('--epochs',     type=int, default=300)
    p.add_argument('--warmup',     type=int, default=40,  help='Supervised-only epochs before GAN')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr_g',       type=float, default=1e-4)
    p.add_argument('--lr_d',       type=float, default=1e-4)
    p.add_argument('--base_c',     type=int, default=64)
    p.add_argument('--val_ratio',  type=float, default=0.2)
    p.add_argument('--seed',       type=int, default=42)
    p.add_argument('--n_workers',  type=int, default=0)
    p.add_argument('--clip_grad',  type=float, default=1.0)
    # Loss weights
    p.add_argument('--w_l1',    type=float, default=120.0)
    p.add_argument('--w_ssim',  type=float, default=15.0)
    p.add_argument('--w_grad',  type=float, default=15.0)
    p.add_argument('--w_vgg',   type=float, default=8.0)
    p.add_argument('--w_adv',   type=float, default=1.0)
    p.add_argument('--w_aux',   type=float, default=5.0)
    p.add_argument('--fg_alpha', type=float, default=8.0)
    p.add_argument('--gamma',    type=float, default=2.0)
    return p.parse_args()


# ─── Training ────────────────────────────────────────────────────────────────

def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    ckpt_dir = os.path.join(args.out_dir, 'checkpoints_v21')
    viz_dir  = os.path.join(args.out_dir, 'visualizations_v21')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(viz_dir,  exist_ok=True)

    print("=" * 75)
    print("  V21 DenseUNet + CBAM + Deep Supervision + Focal-FG-L1 + Multi-Scale SSIM")
    print(f"  Input: 512x512 | Warmup: {args.warmup} ep | Total: {args.epochs} ep")
    print(f"  Losses: FocalFG-L1={args.w_l1}(alpha={args.fg_alpha},gamma={args.gamma}), "
          f"MS-SSIM={args.w_ssim}, Grad={args.w_grad}, VGG={args.w_vgg}, "
          f"adv={args.w_adv}, aux={args.w_aux}")
    print("=" * 75)

    # Datasets
    train_ds = MitoDatasetV21(args.data_dir, 'train', val_ratio=args.val_ratio,
                               seed=args.seed, cache=True)
    val_ds   = MitoDatasetV21(args.data_dir, 'val',   val_ratio=args.val_ratio,
                               seed=args.seed, cache=True)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.n_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                          num_workers=args.n_workers, pin_memory=True)

    print(f"\nTrain batches: {len(train_dl)} | Val batches: {len(val_dl)}")

    # Models
    G = DenseUNetV21(in_chans=1, out_chans=1, base_c=args.base_c).to(device)
    D = PatchGANDiscriminator(in_chans_cond=1, in_chans_target=1, ndf=64).to(device)

    g_params = sum(p.numel() for p in G.parameters() if p.requires_grad)
    d_params = sum(p.numel() for p in D.parameters() if p.requires_grad)
    print(f"Generator:     {g_params/1e6:.2f}M params")
    print(f"Discriminator: {d_params/1e6:.2f}M params")

    # Optimizers — AdamW for better regularization
    opt_G = torch.optim.AdamW(G.parameters(), lr=args.lr_g, betas=(0.5, 0.999),
                               weight_decay=1e-4)
    opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.5, 0.999),
                               weight_decay=1e-4)

    # LR: constant for first 2/3, cosine decay for last 1/3
    two_thirds = int(args.epochs * 2 / 3)
    def lr_lambda(ep):
        if ep <= two_thirds:
            return 1.0
        progress = (ep - two_thirds) / (args.epochs - two_thirds)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    # Losses
    crit_G   = GeneratorLossV21(args.w_l1, args.w_ssim, args.w_grad, args.w_vgg,
                                 args.w_adv, args.w_aux, args.fg_alpha, args.gamma).to(device)
    crit_GAN = GANLoss(mode='lsgan').to(device)

    best_psnr = 0.0
    best_ssim = 0.0

    # Fixed validation batch for visualization
    viz_tidt, viz_gt = None, None
    for t, r, _ in val_dl:
        viz_tidt = t[:4].clone()
        viz_gt   = r[:4].clone()
        break

    print(f"\nStarting V21 training: {args.epochs} epochs\n")

    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        t0 = time.time()
        is_gan_phase = (epoch > args.warmup)

        g_total, g_l1, g_ssim, g_grad, g_vgg, g_adv, g_aux = 0., 0., 0., 0., 0., 0., 0.

        for tidt, txred, _ in train_dl:
            tidt  = tidt.to(device, non_blocking=True)
            txred = txred.to(device, non_blocking=True)

            # ── Step D (GAN phase only) ──
            if is_gan_phase:
                G.eval()
                with torch.no_grad():
                    fake_out = G(tidt)
                    fake = fake_out if isinstance(fake_out, torch.Tensor) else fake_out[0]
                G.train()
                loss_D = (crit_GAN(D(tidt, txred), True) +
                          crit_GAN(D(tidt, fake.detach()), False)) * 0.5

                opt_D.zero_grad(set_to_none=True)
                loss_D.backward()
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(D.parameters(), args.clip_grad)
                opt_D.step()

            # ── Step G ──
            out = G(tidt)
            if isinstance(out, tuple):
                pred, aux_preds = out[0], out[1]
            else:
                pred, aux_preds = out, None

            d_fake = D(tidt, pred) if is_gan_phase else None
            loss_G, info = crit_G(pred, txred, d_fake, aux_preds)

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(G.parameters(), args.clip_grad)
            opt_G.step()

            g_total += info['total'].item()
            g_l1    += info['l1'].item()
            g_ssim  += info['ssim'].item()
            g_grad  += info['grad'].item()
            g_vgg   += info['vgg'].item()
            g_adv   += info['adv'].item()
            g_aux   += info['aux'].item() if not isinstance(info['aux'], float) else info['aux']

        sched_G.step()
        sched_D.step()

        dt = time.time() - t0
        n  = len(train_dl)
        ph = '[GAN ]' if is_gan_phase else '[WARM]'

        print(f"{ph} Ep [{epoch:03d}/{args.epochs}] [{dt:.0f}s] "
              f"G={g_total/n:.2f} | FocalL1={g_l1/n:.4f} | "
              f"SSIM_L={g_ssim/n:.4f} | Grad_L={g_grad/n:.4f} | "
              f"VGG_L={g_vgg/n:.4f} | adv={g_adv/n:.4f} | "
              f"aux={g_aux/n:.4f} | LR={opt_G.param_groups[0]['lr']:.2e}")

        # ── Validation ──
        G.eval()
        val_ssim, val_psnr, val_l1 = 0., 0., 0.
        with torch.no_grad():
            for t_v, r_v, _ in val_dl:
                t_v = t_v.to(device)
                r_v = r_v.to(device)
                out = G(t_v)
                pv = out if isinstance(out, torch.Tensor) else out[0]
                val_ssim += compute_ssim(pv, r_v)
                val_psnr += compute_psnr(pv, r_v)
                val_l1   += torch.mean(torch.abs(pv.float() - r_v.float())).item()

        nv = len(val_dl)
        val_ssim /= nv; val_psnr /= nv; val_l1 /= nv
        print(f"  >>> Val SSIM={val_ssim:.4f} | PSNR={val_psnr:.2f}dB | L1={val_l1:.4f}")

        # Save best model (track PSNR as primary metric)
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_ssim = val_ssim
            torch.save({
                'epoch': epoch, 'val_ssim': val_ssim, 'val_psnr': val_psnr,
                'G_state': G.state_dict(), 'D_state': D.state_dict(),
                'args': vars(args),
            }, os.path.join(ckpt_dir, 'best_model.pth'))
            print(f"  *** Best PSNR={best_psnr:.2f}dB (SSIM={val_ssim:.4f}) -> saved best_model.pth")

        if epoch % 50 == 0:
            torch.save({
                'epoch': epoch, 'G_state': G.state_dict(), 'D_state': D.state_dict(),
            }, os.path.join(ckpt_dir, f'epoch_{epoch:04d}.pth'))

        # Visualization (every epoch for monitoring)
        if viz_tidt is not None:
            G.eval()
            with torch.no_grad():
                out = G(viz_tidt.to(device))
                vp = (out if isinstance(out, torch.Tensor) else out[0]).cpu().float()
            save_viz(viz_tidt, viz_gt, vp, epoch, viz_dir)

    print(f"\nDone. Best Val PSNR = {best_psnr:.2f}dB | SSIM = {best_ssim:.4f}")
    print(f"Best model: {os.path.join(ckpt_dir, 'best_model.pth')}")


if __name__ == '__main__':
    train(parse_args())
