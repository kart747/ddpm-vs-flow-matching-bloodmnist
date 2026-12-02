# Results summary

Dataset: bloodmnist 28x28 | epochs per model: 40 | DDPM train 7.8 min, Flow train 4.9 min | evaluator accuracy on real images: 0.918

## Quality vs sampling steps
| model | sampler | steps | class_acc | confidence | diversity | sec_per_64 |
|---|---|---|---|---|---|---|
| DDPM | ddim | 5 | 0.746 | 0.748 | 10.73 | 0.166 |
| DDPM | ddim | 10 | 0.855 | 0.849 | 13.239 | 0.331 |
| DDPM | ddim | 20 | 0.881 | 0.876 | 14.542 | 0.66 |
| DDPM | ddim | 50 | 0.848 | 0.833 | 16.158 | 1.646 |
| Flow Matching | euler | 5 | 0.9 | 0.902 | 11.3 | 0.166 |
| Flow Matching | euler | 10 | 0.932 | 0.938 | 12.835 | 0.33 |
| Flow Matching | euler | 20 | 0.967 | 0.956 | 13.748 | 0.659 |
| Flow Matching | euler | 50 | 0.971 | 0.958 | 14.323 | 1.644 |
| DDPM | ancestral | 1000 | 0.941 | 0.93 | 13.854 | 32.888 |

## Restoration (inpainting)
| mask | model | psnr_hole_db | ssim_full |
|---|---|---|---|
| center | DDPM | 15.719 | 0.786 |
| center | Flow Matching | 16.033 | 0.787 |
| random_boxes | DDPM | 17.454 | 0.87 |
| random_boxes | Flow Matching | 18.076 | 0.878 |