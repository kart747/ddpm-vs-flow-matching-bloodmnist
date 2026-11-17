# Results summary

Dataset: bloodmnist 28x28 | epochs per model: 40 | DDPM train 7.5 min, Flow train 13.3 min | evaluator accuracy on real images: 0.921

## Quality vs sampling steps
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

## Restoration (inpainting)
| mask | model | psnr_hole_db | ssim_full |
|---|---|---|---|
| center | DDPM | 15.719 | 0.786 |
| center | Flow Matching | 16.033 | 0.787 |
| random_boxes | DDPM | 17.454 | 0.87 |
| random_boxes | Flow Matching | 18.076 | 0.878 |