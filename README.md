# Skin Lesion Classification with CNNs (COMP 472)

## Overview
This project investigates convolutional neural networks (CNNs) for skin lesion
classification using multiple public dermatology datasets. We compare three CNN
architectures trained from scratch and via transfer learning.

**Course:** COMP 472 – Artificial Intelligence  
**Institution:** Concordia University  
**Term:** Winter 2026

---

## Models
- ResNet-18
- VGG-16
- MobileNetV2

---

## Datasets
Three public skin lesion datasets: ISIC2017, HAM10000, DERM12345.  
Dataset links and setup instructions are provided in `data/README.md`.

---

## Repository Structure
- **`src/comp472_cnn/`** — core source code  
- **`data/`** — datasets (not tracked)  
- **`configs/`** — training configurations  
- **`scripts/`** — automation scripts  
- **`outputs/`** — metrics, figures, checkpoints  
- **`reports/`** — LaTeX proposal, progress, final report  

---

## Setup
`python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt`

## Training
`export PYTHONPATH=src && python -m comp472_cnn.cli.train \
  --config configs/isic2017_resnet18_scratch.yaml  `

## Evaluation (Pretrained Model)
`python -m comp472_cnn.cli.predict \
  --checkpoint outputs/checkpoints/best_model.pt \
  --data data/sample_test_100`

## Authors
Group X – COMP 472
