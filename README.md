# DDPM vs Flow Matching for Blood-Cell Image Generation & Restoration (BloodMNIST)

NNDL course project comparing two generative models, trained under identical conditions, on
generating and restoring 28×28 blood-cell microscopy images.

## Problem

Diffusion models (DDPM) produce high-quality images but traditionally need hundreds to thousands of
denoising steps to sample. Flow Matching / Rectified Flow learns a straight-line path from noise to
data, which should allow sampling with far fewer steps. We ask: **with the same network, data and
training budget, which approach gives better class-faithful samples per unit of sampling compute,
and which restores corrupted images (inpainting) better?** We test this on BloodMNIST: 8 classes of
peripheral blood cells.

## Method (in plain words)

Both models use **the same U-Net** (28→14→7 resolution, residual blocks, sinusoidal time embedding,
class embedding with an extra "null" class for classifier-free guidance), the same optimizer, the
same EMA, and the same number of epochs.

**DDPM.** Corrupt a real image $x_0$ with Gaussian noise to a random level $t$, and train the
network to predict the noise that was added:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad
\mathcal{L}_{\text{DDPM}} = \mathbb{E}_{x_0,\epsilon,t}\,\big\|\epsilon - \epsilon_\theta(x_t, t, y)\big\|^2$$

Sampling: either the original 1000-step ancestral sampler, or **DDIM** (deterministic, any number of steps).

**Flow Matching (rectified flow).** Draw a point on the straight line between noise $x_0$ and a real
image $x_1$, and train the network to predict the (constant) velocity along that line:

$$x_t = (1-t)\,x_0 + t\,x_1,\qquad
\mathcal{L}_{\text{FM}} = \mathbb{E}_{x_0,x_1,t}\,\big\|(x_1 - x_0) - v_\theta(x_t, t, y)\big\|^2$$

Sampling: start from noise and take Euler steps $x \leftarrow x + v_\theta\,\Delta t$.

**Guidance and restoration.** Both models use classifier-free guidance (label dropout 10%, scale 2.0).
For inpainting no extra training is used: at each sampling step the known pixels are pasted back in
at the matching noise level / point on the path (RePaint-style), unconditionally.

**Evaluation.** A small CNN trained on real BloodMNIST scores generated images: *class accuracy*
(is a generated "eosinophil" classified as an eosinophil?), *confidence*, and *diversity* (mean
pairwise distance within a class). Inpainting is scored by PSNR on the missing region and full-image SSIM.

## Dataset

[MedMNIST v2](https://medmnist.com/) **BloodMNIST**: 17,092 RGB images (11,959 train / 1,712 val /
3,421 test) at 28×28, 8 classes: basophil, eosinophil, erythroblast, immature granulocytes,
lymphocyte, monocyte, neutrophil, platelet. Downloaded automatically by the `medmnist` package.

## Setup & run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # install a torch build matching your CUDA driver
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"

# 1) full pipeline: data, training both models, experiments, figures (~50 min on an RTX 3050)
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 nndl_ddpm_vs_flow.ipynb

# 2) interactive demo (uses checkpoints/ and results/ written by the notebook)
.venv/bin/python app.py                       # open http://127.0.0.1:7860
```

The app has four tabs: **Generate** (model, class, steps, CFG scale, seed → image, 8-frame trajectory,
time, evaluator prediction), **Compare** (DDPM vs Flow side by side), **Restore** (test image + mask →
both restorations with hole PSNR) and **Results** (static summary and figures).

Layout: `nndl_ddpm_vs_flow.ipynb` (executed, outputs saved) · `src/models.py` (model code, identical
to the notebook) · `app.py` · `checkpoints/` · `results/` · `figures/`.

## Results

Dataset: bloodmnist 28×28 · **40 epochs per model** · DDPM train 7.5 min, Flow train 13.3 min (RTX 3050 Laptop) ·
evaluator accuracy on real test images: **0.921**

### Quality vs sampling steps (64 images per class, 512 total)

| model | sampler | steps | class_acc | confidence | diversity | sec_per_64 |
|---|---|---|---|---|---|---|
| DDPM | ddim | 5 | 0.877 | 0.855 | 10.73 | 0.458 |
| DDPM | ddim | 10 | 0.934 | 0.925 | 13.239 | 0.917 |
| DDPM | ddim | 20 | 0.961 | 0.945 | 14.542 | 1.914 |
| DDPM | ddim | 50 | 0.914 | 0.891 | 16.158 | 4.767 |
| Flow Matching | euler | 5 | 0.963 | 0.952 | 11.3 | 0.475 |
| Flow Matching | euler | 10 | 0.986 | 0.973 | 12.835 | 0.91 |
| Flow Matching | euler | 20 | 0.984 | 0.972 | 13.748 | 1.619 |
| Flow Matching | euler | 50 | 0.977 | 0.967 | 14.323 | 3.86 |
| DDPM | ancestral | 1000 | 0.938 | 0.926 | 13.854 | 93.472 |

### Restoration (inpainting, 200 test images, 20 steps)

| mask | model | psnr_hole_db | ssim_full |
|---|---|---|---|
| center | DDPM | 15.719 | 0.786 |
| center | Flow Matching | 16.033 | 0.787 |
| random_boxes | DDPM | 17.454 | 0.87 |
| random_boxes | Flow Matching | 18.076 | 0.878 |

### Figures

| DDPM (DDIM, 50 steps) | Flow Matching (Euler, 20 steps) |
|---|---|
| ![DDPM samples](figures/samples_ddpm.png) | ![Flow samples](figures/samples_flow.png) |

One row per class (top to bottom: basophil, eosinophil, erythroblast, immature granulocytes,
lymphocyte, monocyte, neutrophil, platelet).

![Noise to image trajectory](figures/trajectory.png)

![Quality vs sampling steps](figures/quality_vs_steps.png)

![Inpainting, center mask](figures/inpaint_center.png)

## Observations

All statements refer to the tables above (single training run, single seed).

- **Flow Matching is much better at very few steps.** At 5 steps Flow reaches 0.963 class accuracy
  vs 0.877 for DDPM-DDIM; at 10 steps 0.986 vs 0.934.
- **Flow Matching is better at every step count tested** (5/10/20/50) on class accuracy and confidence.
  Its accuracy is essentially flat from 10 to 50 steps (0.986 → 0.977).
- **DDPM-DDIM is not monotonic in steps:** it peaks at 20 steps (0.961) and drops at 50 (0.914).
- **Few-step samplers match or beat the original 1000-step DDPM.** Ancestral DDPM scores 0.938 and
  takes 93.5 s per 64 images; Flow with 10 steps scores 0.986 in 0.91 s (about 100× less time), and
  DDIM with 20 steps scores 0.961 in 1.9 s.
- **Diversity grows with step count for both models.** At 50 steps DDPM samples are more diverse
  (16.16 vs 14.32); at 5 steps Flow is slightly more diverse (11.30 vs 10.73). Part of Flow's
  accuracy advantage may come from less varied samples.
- Generated images score *above* the evaluator's accuracy on real images (0.921). This means
  guided samples are easier, more prototypical examples for the classifier, not that they are "better
  than real". It is a limitation of classifier-based metrics.
- **Cost per step is about the same** (same U-Net): ~0.46 s vs 0.48 s per 64 images at 5 steps. At 20
  and 50 steps Flow was slightly faster (1.62 vs 1.91 s; 3.86 vs 4.77 s).
- **Inpainting: Flow is slightly better**: +0.31 dB hole PSNR on center masks and +0.62 dB on random
  boxes. SSIM is nearly identical (0.787 vs 0.786; 0.878 vs 0.870). These margins are small and come
  from one seed.
- Training loss converged smoothly for both models (see `figures/training_loss.png`). The wall-clock
  gap (7.5 vs 13.3 min for the same 40 epochs) is not a property of the method; both do one
  forward/backward pass per batch. The Flow run shared the GPU with another process.

## Limitations

- **28×28 images only**: fine morphology (granules, chromatin) is barely resolved.
- **Small model, short training**: a 2.5 M-parameter U-Net trained for 40 epochs (~8–13 min) per model;
  results may change with longer training or larger models.
- **Classifier-based metrics instead of FID**: class accuracy/confidence/diversity from a small CNN
  (92% test accuracy) are a proxy for quality; they reward prototypical images and do not measure
  realism or coverage the way FID/precision-recall would.
- **Single run, single seed**, with no confidence intervals.
- Inpainting uses a simple paste-back scheme without resampling (RePaint jumps), with unconditional sampling.
- **Not for clinical use.** This is an educational comparison of generative models; generated or
  restored images must not be used for diagnosis.

## References

- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023.
- X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023.
- J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop / arXiv 2022.
- J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni. *MedMNIST v2: A Large-Scale
  Lightweight Benchmark for 2D and 3D Biomedical Image Classification.* Scientific Data, 2023.
