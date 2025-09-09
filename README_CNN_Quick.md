# Mpox Lesion CNN — Quick README

A tiny PyTorch project to classify skin images as **Mpox**, **Measles**, **Chickenpox**, or **Normal**. Includes a lightweight **MpoxCNN** and a pretrained **ResNet-18**.


---


## Problem Statement — Mpox Image Triage in the DRC
### Mpox remains endemic in the Democratic Republic of the Congo (DRC), where lab capacity and specialist access are limited. 
### Frontline workers and clinics often capture phone photos of skin lesions, but rapid clinical diagnosis is hard. 
### We need a lightweight,reliable computer-vision system that, given a lesion image, prioritizes likely mpox among visually similar conditions (measles, chickenpox) and 
### normal skin to guide follow-up—for triage, not diagnosis. Focusting the number of cases for at least 6 months is also important as it will help plan on how to fight the disease.

## Goals:
### 1. Build a clean, reproducible pipeline to load, split, and preprocess lesion images (train/val/test).
### 2. Train two classifiers: a custom CNN (MpoxCNN) and a pretrained ResNet-18 fine-tuned on the dataset.
### 3. Handle class imbalance with balanced sampling and/or loss weighting; track macro-F1.
### 4. Validate rigorously using early stopping, confusion matrices, and a held-out/external test set.
### 5. Optimize for sensitivity on Mpox (high recall) while controlling false positives (precision)
### 6. Compare models on accuracy, macro-F1, latency, and footprint to recommend a deployable model.


## 1) Data layout
Place images in an ImageFolder structure:
```
datasets/monkeypox-2/
├─ Chickenpox/
├─ Measles/
├─ Monkeypox/
└─ Normal/
```

---

## 2) Setup
```bash
pip install torch torchvision torchaudio
pip install numpy scikit-learn matplotlib tqdm
```

---

## 3) Run (notebook or script)
- Set `data_path = "./datasets/monkeypox-2"`.
- Choose a model:
  - **MpoxCNN** (small, from scratch)  
  - **ResNet-18** (pretrained → fine-tune; head-warmup then unfreeze)

The code already handles:
- Train/val split (stratified),
- **Balanced sampling** on train,
- **Label smoothing** (`CrossEntropyLoss(label_smoothing=0.05)`),
- **AdamW** optimizer + **ReduceLROnPlateau**,
- **Early stopping**,
- **AMP** (mixed precision on CUDA).

---

## 4) Metrics & visuals
The notebook prints:
- **Accuracy**, **Macro-F1** (recommended),
- **Classification report** and **confusion matrix** for validation.

Minimal evaluation snippet:
```python
from sklearn.metrics import classification_report, confusion_matrix
y_true, y_pred = [], []
model.eval()
with torch.no_grad():
    for x, y in val_loader:
        y_true += y.tolist()
        y_pred += model(x.to(DEVICE)).argmax(1).cpu().tolist()
print(classification_report(y_true, y_pred, target_names=class_names))
print(confusion_matrix(y_true, y_pred))
```

---

## 5) Results
- **MpoxCNN**: Macro-F1 ≈ **0.85**  
- **ResNet-18 (fine-tuned)**: Macro-F1 ≈ **0.98**, **Mpox recall ≈ 1.00**



---
