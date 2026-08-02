# Image Quality Assessment (IQA) CNN

A convolutional neural network that scores the perceptual quality of an image and
identifies its dominant distortion (clean, JPEG compression, blur, or noise). It is a
compact, CPU-runnable implementation of automated perceptual quality assessment.

Built with PyTorch, torchvision, Pillow/OpenCV, NumPy, and scikit-learn.

## Overview

Reference image-quality datasets (LIVE, TID2013, KADID-10k) take clean images, apply
controlled distortions at known severities, and collect quality labels. This project
implements a lightweight version of that idea: it generates distortions on clean
images, trains a CNN to recognize the distortion type and rate quality, and evaluates
the model with proper metrics.

## Architecture

```
image -> random distortion (JPEG / blur / noise) -> CNN backbone -> two heads:
                                                         |- distortion type (4-class)
                                                         |- quality band (3-class)
```

- A shared convolutional backbone feeds two output heads: one predicts the distortion
  type, the other predicts a quality band. The loss is the sum of both cross-entropies.
- Distortion functions degrade images at known severities, which become the labels —
  the same approach used to build synthetic IQA training data.
- Each source image is distorted differently every time it is sampled (on-the-fly
  augmentation).
- Global average pooling makes the model tolerant of input size.

## Installation

```bash
pip install torch torchvision numpy pillow scikit-learn matplotlib
```

## Usage

```bash
# Train on a folder of images (jpg/png). Labels are generated automatically.
python iqa_cnn.py --data ./images --epochs 8

# Or run on synthetic patches with no dataset:
python iqa_cnn.py --demo --epochs 5
```

Training prints per-epoch accuracy for both tasks and ends with a classification
report and confusion matrix. A trained model is saved to `iqa_model.pt`.

## How it works

- **Dataset:** loads clean images, applies a random distortion on the fly, and returns
  the distorted tensor with two labels (distortion type and quality band).
- **Model:** a compact CNN with batch norm and dropout, ending in global average
  pooling and two linear heads.
- **Training:** multi-task cross-entropy, Adam optimizer, with accuracy, per-class
  reports, and a confusion matrix on a held-out validation split.

## Tech stack

Python, PyTorch, torchvision, OpenCV/Pillow, NumPy, scikit-learn.

## Possible extensions

- Replace the quality-band classifier with a regression head trained on a real IQA
  dataset (KADID-10k, TID2013) against human opinion scores.
- Add SSIM/PSNR classical baselines for comparison.
- Report correlation with human scores (SROCC/PLCC).

## License

MIT
