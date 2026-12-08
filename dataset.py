import os, random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter, map_coordinates


def normalize_tidt(arr):
    f = arr.astype(np.float32)
    lo, hi = np.percentile(f, 0.5), np.percentile(f, 99.5)
    if hi - lo < 1e-3:
        return np.zeros_like(f)
    img = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    blurred = gaussian_filter(img, sigma=2.0)
    img = np.clip(img + 0.5 * (img - blurred), 0.0, 1.0)
    return img


def normalize_txred(arr):
    f = arr.astype(np.float32)
    lo = np.percentile(f, 0.5)
    hi = np.percentile(f, 99.5)
    if hi - lo < 2.0:
        hi = lo + max(5.0, f.max() - f.min() + 1e-3)
    return np.clip((f - lo) / (hi - lo), 0.0, 1.0)


def elastic_deform(img1, img2, alpha=25, sigma=5, seed=None):
    rng = np.random.RandomState(seed)
    H, W = img1.shape
    dx = gaussian_filter(rng.randn(H, W) * alpha, sigma)
    dy = gaussian_filter(rng.randn(H, W) * alpha, sigma)
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords = [y_coords + dy, x_coords + dx]
    out1 = map_coordinates(img1, coords, order=1, mode='reflect')
    out2 = map_coordinates(img2, coords, order=1, mode='reflect')
    return out1.astype(np.float32), out2.astype(np.float32)


class MitoDatasetV21(Dataset):
    def __init__(self, data_dir, mode='train', target_size=(512, 512),
                 val_ratio=0.2, seed=42, cache=True):
        super().__init__()
        self.mode = mode
        self.target_size = target_size
        self.augment = (mode == 'train')
        pairs = self._discover_pairs(data_dir)
        pairs.sort(key=lambda x: x['tidt'])
        rng = random.Random(seed)
        rng.shuffle(pairs)
        n_val = max(1, int(len(pairs) * val_ratio))
        self.samples = pairs[:-n_val] if mode == 'train' else pairs[-n_val:]
        print(f"[V21 Dataset {mode.upper()}] {len(self.samples)} pairs (total: {len(pairs)}, input: {target_size[0]}x{target_size[1]})")
        self.cache = None
        if cache:
            print(f"  Caching {len(self.samples)} samples into RAM...")
            self.cache = []
            for s in self.samples:
                t, r = self._load(s)
                self.cache.append((t, r, s['tidt']))
            print(f"  Caching Done.")

    def _discover_pairs(self, data_dir):
        pairs = []
        for root, dirs, files in os.walk(data_dir):
            dirs.sort()
            if os.path.basename(root) != 'TIDT':
                continue
            view_dir = os.path.dirname(root)
            txred_dir = os.path.join(view_dir, 'TxRed')
            if not os.path.isdir(txred_dir):
                continue
            for sub_root, _, sub_files in os.walk(root):
                for f in sorted(sub_files):
                    if not f.lower().endswith('.png'):
                        continue
                    tidt_path = os.path.normpath(os.path.join(sub_root, f))
                    rel = os.path.relpath(tidt_path, root)
                    txred_path = os.path.normpath(os.path.join(txred_dir, rel))
                    if os.path.isfile(txred_path):
                        pairs.append({'tidt': tidt_path, 'txred': txred_path})
        if not pairs:
            raise FileNotFoundError(f"No TIDT/TxRed pairs found under {data_dir}")
        return pairs

    def _load(self, sample):
        def read(path):
            return np.array(
                Image.open(path).convert('L').resize(self.target_size, Image.BILINEAR),
                dtype=np.uint8
            )
        t = normalize_tidt(read(sample['tidt'])).astype(np.float32)
        r = normalize_txred(read(sample['txred'])).astype(np.float32)
        return t, r

    def _apply_augment(self, t_np, r_np):
        tt = torch.from_numpy(t_np).unsqueeze(0)
        rt = torch.from_numpy(r_np).unsqueeze(0)
        if random.random() > 0.5:
            tt, rt = TF.hflip(tt), TF.hflip(rt)
        if random.random() > 0.5:
            tt, rt = TF.vflip(tt), TF.vflip(rt)
        if random.random() > 0.5:
            ang = random.choice([90, 180, 270])
            tt = TF.rotate(tt, ang)
            rt = TF.rotate(rt, ang)
        if random.random() > 0.5:
            H, W = tt.shape[-2], tt.shape[-1]
            scale = random.uniform(0.75, 1.0)
            ch, cw = int(H * scale), int(W * scale)
            top  = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
            tt = TF.resized_crop(tt, top, left, ch, cw, [H, W], antialias=True)
            rt = TF.resized_crop(rt, top, left, ch, cw, [H, W], antialias=True)
        if random.random() > 0.80:
            t_np2 = tt.squeeze(0).numpy()
            r_np2 = rt.squeeze(0).numpy()
            t_np2, r_np2 = elastic_deform(t_np2, r_np2, alpha=20, sigma=5, seed=random.randint(0, 9999))
            tt = torch.from_numpy(t_np2).unsqueeze(0)
            rt = torch.from_numpy(r_np2).unsqueeze(0)
        if random.random() > 0.5:
            noise = torch.randn_like(tt) * random.uniform(0.005, 0.015)
            tt = torch.clamp(tt + noise, 0.0, 1.0)
        return tt, rt

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.cache is not None:
            t_np, r_np, path = self.cache[idx]
        else:
            s = self.samples[idx]
            t_np, r_np = self._load(s)
            path = s['tidt']
        if self.augment:
            tt, rt = self._apply_augment(t_np.copy(), r_np.copy())
        else:
            tt = torch.from_numpy(t_np).unsqueeze(0)
            rt = torch.from_numpy(r_np).unsqueeze(0)
        return tt, rt, path
