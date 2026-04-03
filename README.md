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
- ResNet-50
- VGG-16
- MobileNetV2

---

## Datasets
Public skin lesion datasets (e.g. ISIC, HAM10000).  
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
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training
```bash
python -m comp472_cnn.cli.train \
  --config configs/isic2017.yaml \
  --model resnet50 \
  --mode scratch
```

## Evaluation (Pretrained Model)
```bash
python -m comp472_cnn.cli.predict \
  --checkpoint outputs/checkpoints/best_model.pt \
  --data data/sample_test_100
```

## Authors
Group X – COMP 472
