"""Gradio demo: DDPM vs Flow Matching on BloodMNIST.

Run:  .venv/bin/python app.py   (after executing the notebook, which writes checkpoints/ and results/)
"""
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.models import (CONFIG, DATASET, IMG_SIZE, N_CLASSES, SEED, DDPM, FlowMatching, SmallCNN,
                        UNet, device, N_CH)

ROOT = Path(__file__).resolve().parent
CKPT_DIR, RESULTS_DIR, FIG_DIR, DATA_DIR = (ROOT / d for d in ("checkpoints", "results", "figures", "data"))

# ---------------- class names ----------------
try:
    from medmnist import INFO
    CLASS_NAMES = [INFO[DATASET]["label"][str(i)] for i in range(N_CLASSES)]
except Exception:
    CLASS_NAMES = [f"class {i}" for i in range(N_CLASSES)]
DISPLAY_NAMES = [n.split("(")[0].strip() for n in CLASS_NAMES]   # "immature granulocytes(myelo...)" -> short


# ---------------- load models once ----------------
def load_unet(tag):
    m = UNet(N_CH, n_classes=N_CLASSES).to(device)
    m.load_state_dict(torch.load(CKPT_DIR / f"{tag}.pt", map_location=device)["ema"])
    return m.eval()

MODELS = {"DDPM": (DDPM(), load_unet("ddpm")), "Flow Matching": (FlowMatching(), load_unet("flow"))}
CLF = SmallCNN().to(device)
CLF.load_state_dict(torch.load(CKPT_DIR / "classifier.pt", map_location=device))
CLF.eval()

TEST_DS = None
def test_ds():
    global TEST_DS
    if TEST_DS is None:
        import medmnist
        from torchvision import transforms
        from medmnist import INFO
        info = INFO[DATASET]
        tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * N_CH, [0.5] * N_CH)])
        DATA_DIR.mkdir(exist_ok=True)
        TEST_DS = getattr(medmnist, info["python_class"])(split="test", download=True, size=IMG_SIZE,
                                                          root=str(DATA_DIR), transform=tfm)
    return TEST_DS


# ---------------- helpers ----------------
def to_pil(x, size=224):
    """[-1,1] tensor (C,H,W) -> nearest-upscaled PIL image."""
    a = ((x.detach().float().cpu().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((size, size), Image.NEAREST)

def seeded_noise(seed):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(1, N_CH, IMG_SIZE, IMG_SIZE, generator=g).to(device)

def sync():
    if device == "cuda":
        torch.cuda.synchronize()

def pick8(frames):
    idx = np.linspace(0, len(frames) - 1, 8).round().astype(int)
    return [frames[k][0] for k in idx]

@torch.no_grad()
def evaluate(x):
    p = F.softmax(CLF(x), 1)[0]
    k = int(p.argmax())
    return k, float(p[k])

@torch.no_grad()
def generate_one(model_name, cls, steps, cfg, seed):
    method, model = MODELS[model_name]
    y = torch.tensor([int(cls)], device=device)
    torch.manual_seed(int(seed))
    sync(); t0 = time.time()
    x, frames = method.sample(model, y, steps=int(steps), w=float(cfg), noise=seeded_noise(seed), n_frames=8)
    sync()
    return x, frames, time.time() - t0


# ---------------- tab callbacks ----------------
def on_generate(model_name, cls_name, steps, cfg, seed):
    cls = DISPLAY_NAMES.index(cls_name)
    x, frames, secs = generate_one(model_name, cls, steps, cfg, seed)
    k, conf = evaluate(x)
    traj = [(to_pil(f, 112), f"frame {i}") for i, f in enumerate(pick8(frames))]
    ok = "✅" if k == cls else "❌"
    info = (f"**Generation time:** {secs * 1000:.0f} ms ({int(steps)} steps, {device})  \n"
            f"**Evaluator:** {DISPLAY_NAMES[k]} ({conf:.1%}) {ok} requested *{cls_name}*")
    return to_pil(x[0]), traj, info

def on_compare(cls_name, steps, cfg, seed):
    cls = DISPLAY_NAMES.index(cls_name)
    outs = []
    for name in ("DDPM", "Flow Matching"):
        x, _, secs = generate_one(name, cls, steps, cfg, seed)
        k, conf = evaluate(x)
        outs += [to_pil(x[0]), f"**{name}:** {secs * 1000:.0f} ms · evaluator → {DISPLAY_NAMES[k]} ({conf:.1%})"]
    return outs

def make_mask(kind, seed):
    """Same mask logic as the notebook's make_masks, for one image."""
    g = torch.Generator().manual_seed(int(seed))
    m = torch.ones(1, 1, IMG_SIZE, IMG_SIZE)
    if kind == "center":
        m[:, :, 8:20, 8:20] = 0
    else:
        for _ in range(int(torch.randint(1, 4, (1,), generator=g))):
            s = int(torch.randint(5, 11, (1,), generator=g))
            r, c = [int(v) for v in torch.randint(0, IMG_SIZE - s, (2,), generator=g)]
            m[:, :, r:r + s, c:c + s] = 0
    return m.to(device)

def psnr_hole(pred, target, keep):
    hole = (1 - keep).expand_as(target)
    a, b = (pred.clamp(-1, 1) + 1) / 2, (target.clamp(-1, 1) + 1) / 2
    mse = (((a - b) ** 2) * hole).sum() / hole.sum().clamp(min=1)
    return float(10 * torch.log10(1 / mse.clamp(min=1e-10)))

@torch.no_grad()
def on_restore(idx, kind, steps, seed):
    ds = test_ds()
    idx = int(np.clip(idx, 0, len(ds) - 1))
    real = ds[idx][0][None].to(device)
    keep = make_mask("center" if kind == "center" else "random_boxes", seed)
    corrupted = real * keep + (1 - keep) * -1
    null_y = torch.full((1,), N_CLASSES, device=device)
    outs, lines = [], []
    for name in ("DDPM", "Flow Matching"):
        method, model = MODELS[name]
        torch.manual_seed(int(seed))
        out, _ = method.sample(model, null_y, steps=int(steps), w=0, n_frames=2, known=real, keep_mask=keep,
                               noise=seeded_noise(seed))
        outs.append(to_pil(out[0]))
        lines.append(f"**{name}** PSNR (hole): {psnr_hole(out, real, keep):.2f} dB")
    label = int(np.asarray(ds.labels[idx]).reshape(-1)[0])
    return [to_pil(real[0]), to_pil(corrupted[0]), *outs,
            f"Test image #{idx} · true class: {DISPLAY_NAMES[label]}  \n" + "  \n".join(lines)]


# ---------------- UI ----------------
def fig(name):
    p = FIG_DIR / name
    return str(p) if p.exists() else None

summary_md = (RESULTS_DIR / "summary.md").read_text() if (RESULTS_DIR / "summary.md").exists() else "_Run the notebook first._"

with gr.Blocks(title="DDPM vs Flow Matching · BloodMNIST") as demo:
    gr.Markdown(f"# DDPM vs Flow Matching · BloodMNIST\nSame U-Net, same data, {CONFIG.get('epochs', '?')} epochs each. "
                f"Running on **{device}**. Images are 28×28, shown upscaled (nearest).")

    with gr.Tab("Generate"):
        with gr.Row():
            with gr.Column():
                g_model = gr.Radio(["DDPM", "Flow Matching"], value="Flow Matching", label="Model")
                g_cls = gr.Dropdown(DISPLAY_NAMES, value=DISPLAY_NAMES[0], label="Cell type")
                g_steps = gr.Slider(1, 100, value=20, step=1, label="Sampling steps")
                g_cfg = gr.Slider(0, 5, value=2.0, step=0.1, label="CFG scale")
                g_seed = gr.Number(value=SEED, precision=0, label="Seed")
                g_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                g_img = gr.Image(label="Generated (224px)", type="pil")
                g_info = gr.Markdown()
        g_traj = gr.Gallery(label="Trajectory: noise → image", columns=8, height="auto")
        g_btn.click(on_generate, [g_model, g_cls, g_steps, g_cfg, g_seed], [g_img, g_traj, g_info])

    with gr.Tab("Compare"):
        with gr.Row():
            c_cls = gr.Dropdown(DISPLAY_NAMES, value=DISPLAY_NAMES[0], label="Cell type")
            c_steps = gr.Slider(1, 100, value=20, step=1, label="Sampling steps")
            c_cfg = gr.Slider(0, 5, value=2.0, step=0.1, label="CFG scale")
            c_seed = gr.Number(value=SEED, precision=0, label="Seed")
        c_btn = gr.Button("Compare", variant="primary")
        with gr.Row():
            with gr.Column():
                c_d_img = gr.Image(label="DDPM (DDIM)", type="pil"); c_d_info = gr.Markdown()
            with gr.Column():
                c_f_img = gr.Image(label="Flow Matching (Euler)", type="pil"); c_f_info = gr.Markdown()
        c_btn.click(on_compare, [c_cls, c_steps, c_cfg, c_seed], [c_d_img, c_d_info, c_f_img, c_f_info])

    with gr.Tab("Restore"):
        with gr.Row():
            r_idx = gr.Number(value=0, precision=0, label="Test image index (0–3420)")
            r_kind = gr.Radio(["center", "random boxes"], value="center", label="Mask")
            r_steps = gr.Slider(1, 100, value=20, step=1, label="Sampling steps")
            r_seed = gr.Number(value=SEED, precision=0, label="Seed (mask + noise)")
        r_btn = gr.Button("Restore", variant="primary")
        with gr.Row():
            r_orig = gr.Image(label="Original", type="pil")
            r_corr = gr.Image(label="Corrupted", type="pil")
            r_d = gr.Image(label="DDPM restored", type="pil")
            r_f = gr.Image(label="Flow restored", type="pil")
        r_info = gr.Markdown()
        r_btn.click(on_restore, [r_idx, r_kind, r_steps, r_seed], [r_orig, r_corr, r_d, r_f, r_info])

    with gr.Tab("Results"):
        gr.Markdown(summary_md)
        for name, label in [("quality_vs_steps.png", "Quality vs sampling steps"),
                            ("training_loss.png", "Training loss"),
                            ("trajectory.png", "Noise → image trajectory"),
                            ("inpaint_center.png", "Inpainting: center mask"),
                            ("inpaint_random_boxes.png", "Inpainting: random boxes")]:
            if fig(name):
                gr.Image(fig(name), label=label, interactive=False)

if __name__ == "__main__":
    demo.launch()
