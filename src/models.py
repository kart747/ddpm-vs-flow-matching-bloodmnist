"""Model definitions copied verbatim from nndl_ddpm_vs_flow.ipynb so the saved checkpoints load.

Config constants are read from results/config.json (written by the notebook) when present.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "results" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}

# ---------------- config (same defaults as the notebook) ----------------
DATASET    = CONFIG.get("dataset", "bloodmnist")
IMG_SIZE   = CONFIG.get("img_size", 28)
T_DDPM     = CONFIG.get("T_ddpm", 1000)
CFG_SCALE  = CONFIG.get("cfg_scale", 2.0)
SEED       = CONFIG.get("seed", 42)
EPOCHS     = CONFIG.get("epochs")
N_CH       = 3
N_CLASSES  = 8

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- shared U-Net ----------------
def timestep_embedding(t, dim):
    # sinusoidal embedding, t in [0,1] scaled to [0,1000]
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = (t.float() * 1000)[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.1):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, in_ch=3, base=64, n_classes=8, emb_dim=256):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 2
        self.emb_dim = emb_dim
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(n_classes + 1, emb_dim)          # +1 = null class
        self.inc = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.d1 = ResBlock(c1, c1, emb_dim); self.down1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)   # 28->14
        self.d2 = ResBlock(c1, c2, emb_dim); self.down2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)   # 14->7
        self.d3 = ResBlock(c2, c3, emb_dim)
        self.m1, self.m2 = ResBlock(c3, c3, emb_dim), ResBlock(c3, c3, emb_dim)
        self.u3 = ResBlock(c3 + c3, c2, emb_dim)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")                                       # 7->14
        self.u2 = ResBlock(c2 + c2, c1, emb_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")                                       # 14->28
        self.u1 = ResBlock(c1 + c1, c1, emb_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, in_ch, 3, padding=1))
    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.emb_dim)) + self.class_emb(y)
        h0 = self.inc(x)
        h1 = self.d1(h0, emb)                       # 28
        h2 = self.d2(self.down1(h1), emb)           # 14
        h3 = self.d3(self.down2(h2), emb)           # 7
        m = self.m2(self.m1(h3, emb), emb)
        u = self.u3(torch.cat([m, h3], 1), emb)
        u = self.u2(torch.cat([self.up2(u), h2], 1), emb)
        u = self.u1(torch.cat([self.up1(u), h1], 1), emb)
        return self.out(u)


# ---------------- DDPM ----------------
class DDPM:
    name = "DDPM"
    def __init__(self, T=T_DDPM, device=device):
        self.T = T
        self.betas = torch.linspace(1e-4, 0.02, T, device=device)
        self.alphas = 1 - self.betas
        self.ab = torch.cumprod(self.alphas, 0)                     # alpha-bar

    def loss(self, model, x0, y):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self.ab[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(model(xt, t / self.T, y), eps)

    def eps(self, model, x, t_int, y, w):
        t = torch.full((x.shape[0],), t_int, device=x.device) / self.T
        if w == 0:
            return model(x, t, y)
        null = torch.full_like(y, N_CLASSES)
        e = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        e_c, e_u = e.chunk(2)
        return e_u + w * (e_c - e_u)                                 # classifier-free guidance

    @torch.no_grad()
    def sample(self, model, y, steps=50, w=CFG_SCALE, sampler="ddim", n_frames=8,
               known=None, keep_mask=None, noise=None):
        # known/keep_mask: for inpainting (keep_mask=1 where pixels are known)
        n = y.shape[0]
        x = noise.clone() if noise is not None else torch.randn(n, N_CH, IMG_SIZE, IMG_SIZE, device=y.device)
        fixed_eps = torch.randn_like(x)
        if sampler == "ancestral":
            ts = list(range(self.T - 1, -1, -1))
        else:
            ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        frames, keep_every = [x.cpu()], max(1, len(ts) // (n_frames - 1))
        for i, t in enumerate(ts):
            if known is not None:          # RePaint-style: paste in known pixels noised to level t
                ab = self.ab[t]
                x = keep_mask * (ab.sqrt() * known + (1 - ab).sqrt() * fixed_eps) + (1 - keep_mask) * x
            e = self.eps(model, x, t, y, w)
            if sampler == "ancestral":
                a, ab, b = self.alphas[t], self.ab[t], self.betas[t]
                x = (x - b / (1 - ab).sqrt() * e) / a.sqrt()
                if t > 0:
                    x = x + b.sqrt() * torch.randn_like(x)
            else:
                ab = self.ab[t]
                ab_prev = self.ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
                x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
            if (i + 1) % keep_every == 0:
                frames.append(x.cpu())
        if known is not None:
            x = keep_mask * known + (1 - keep_mask) * x
        frames[-1] = x.cpu()
        return x.clamp(-1, 1), frames


# ---------------- Flow Matching (rectified flow) ----------------
class FlowMatching:
    name = "Flow Matching"
    def loss(self, model, x1, y):
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        tt = t[:, None, None, None]
        xt = (1 - tt) * x0 + tt * x1
        return F.mse_loss(model(xt, t, y), x1 - x0)

    def vel(self, model, x, t_val, y, w):
        t = torch.full((x.shape[0],), t_val, device=x.device)
        if w == 0:
            return model(x, t, y)
        null = torch.full_like(y, N_CLASSES)
        v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        v_c, v_u = v.chunk(2)
        return v_u + w * (v_c - v_u)

    @torch.no_grad()
    def sample(self, model, y, steps=20, w=CFG_SCALE, sampler="euler", n_frames=8,
               known=None, keep_mask=None, noise=None):
        n = y.shape[0]
        x = noise.clone() if noise is not None else torch.randn(n, N_CH, IMG_SIZE, IMG_SIZE, device=y.device)
        x0 = x.clone()
        dt = 1.0 / steps
        frames, keep_every = [x.cpu()], max(1, steps // (n_frames - 1))
        for i in range(steps):
            t = i * dt
            if known is not None:          # paste in known pixels at the matching point on the path
                x = keep_mask * ((1 - t) * x0 + t * known) + (1 - keep_mask) * x
            x = x + self.vel(model, x, t, y, w) * dt
            if (i + 1) % keep_every == 0:
                frames.append(x.cpu())
        if known is not None:
            x = keep_mask * known + (1 - keep_mask) * x
        frames[-1] = x.cpu()
        return x.clamp(-1, 1), frames


# ---------------- evaluator CNN ----------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(N_CH, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 3 * 3, N_CLASSES))
    def forward(self, x): return self.head(self.f(x))
