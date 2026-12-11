# Ultrasound Well Image Segmentation — U-Net & SegFormer

![Python](https://img.shields.io/badge/python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Semantic segmentation of ultrasonic well-logging images to detect **casing** and **cement (TIE)** interfaces, built for an industrial data challenge proposed by SLB (Centrale Nantes, Oct. 2026).

**Best result: 87.5 % mIoU** on held-out wells with a fine-tuned **SegFormer (MiT-B2)**, up from 79 % for a CNN trained from scratch.

## Problem

An ultrasonic logging tool scans the well wall section by section. Each long section is cut into 2-D patches (160×160 or 160×272 pixels), and every pixel must be classified as:

| Class | Meaning | Share of pixels |
|---|---|---|
| 0 | Background | 85 % |
| 1 | Casing | 9 % |
| 2 | Cement interface (TIE) | 6 % |

Data: 4,410 labelled patches from 6 wells for development, 972 patches from 5 other wells for the blind test. The dataset belongs to the challenge organisers and is **not** included here.

## Approach

1. **Preprocessing** — resize all patches to 160×160 (bilinear for images, nearest-neighbour for masks so class values stay valid), per-patch min-max normalisation, masks rebuilt from flattened CSV rows with the `-1` padding removed, and predictions resized back to the original shape for submission.
2. **Leakage-free validation** — split **by well**, not by patch: wells 5 and 6 (1,908 patches) are kept for validation, so the score reflects generalisation to an unseen well.
3. **Models** (PyTorch, custom `Dataset`/`DataLoader`):

| Model | Initialisation | Loss / optimiser | Val. mIoU |
|---|---|---|---|
| Encoder-decoder CNN (baseline) | from scratch | Cross-entropy, Adam 1e-4, 60 epochs | 79.2 % |
| U-Net, ResNet-34 encoder (`segmentation-models-pytorch`) | ImageNet | Cross-entropy + Dice, AdamW, 25 epochs | 86.9 % |
| **SegFormer MiT-B2** (Hugging Face `transformers`) | ImageNet | Cross-entropy + Dice, AdamW, 25 epochs | **87.5 %** |

The metric is the challenge's official one: IoU per class and per patch, averaged (mIoU).

## Takeaways

- **Transfer learning made the biggest difference** (+8 to +9 mIoU points): low-level filters pre-trained on natural images transfer well to ultrasonic amplitude maps, even with a small dataset.
- **Global context helps**: SegFormer's self-attention follows the long, continuous casing and cement layers across the whole patch slightly better than the U-Net's local convolutions.
- Next steps: a U-Net + SegFormer soft-voting ensemble, test-time augmentation, and self-supervised pre-training on the unlabelled wells provided with the challenge.

## Run it

The notebook was run on Google Colab with a GPU.

1. Get the challenge data (`X_train.zip`, `Y_train.zip`, `X_test.zip`) from the challenge platform and put the archives in `/content`.
2. Install the dependencies: `pip install -r requirements.txt`.
3. Run [`segmentation_segformer_unet.ipynb`](segmentation_segformer_unet.ipynb) from top to bottom. It trains the three models and writes the submission CSV files.

The notebook comments are in French.

## License

MIT — see [LICENSE](LICENSE).
