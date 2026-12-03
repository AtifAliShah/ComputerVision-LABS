# Lab 13 Report: Vision Transformer (ViT) vs. CNN

**Topic:** Inductive Bias, Patch Shuffling & Self-Attention Dynamics  
**Course:** Deep Learning & Computer Vision Laboratory  
**Author:** Atif Ali Shah  
**Student ID:** FA23-BAI-004  
**Degree:** BS Artificial Intelligence  
**Scope:** Part 1 — Coding & Empirical Comparison (Python / PyTorch)

---

## 1. Introduction
Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) represent two fundamentally different paradigms in computer vision. CNNs encode strong **spatial inductive biases**—specifically **local connectivity** and **translation equivariance**—directly into their architecture through sliding convolutional kernels and spatial pooling. Vision Transformers, by contrast, treat an image as a sequence of non-overlapping patches and rely on **global self-attention** and **learned positional embeddings** to model long-range dependencies without built-in 2D locality constraints.

This laboratory empirically compares a 3-layer Standard CNN and a Mini-ViT trained from scratch on a 4-class subset of CIFAR-10, and tests their robustness when global spatial structure is disrupted via **4×4 patch shuffling**.

---

## 2. Objectives
1. Implement **Model A (Standard CNN)** (`Conv2D -> ReLU -> MaxPool` × 3 + linear classification head) and **Model B (Mini-ViT)** (`32×32` input, `4×4` patches, `64` tokens, `D=32`, `2` encoder blocks, `2` attention heads) in PyTorch.
2. Train both models from scratch for **10 epochs** on a balanced 2,000-image CIFAR-10 subset using personalized random seed **34**.
3. Construct a **Patch-Shuffled Test Set** by partitioning each `32×32` test image into a `4×4` grid of `8×8` spatial blocks and permuting their positions.
4. Evaluate both models on **Original** and **Patch-Shuffled** test sets and analyze accuracy, parameter efficiency, training time, and sensitivity to spatial disruption.

---

## 3. Personalization Details
Per the mandatory personalization rule for registration number **FA23-BAI-004**:
- **Assigned Digits:** `d1 = 3`, `d2 = 4`
- **Random Seed:** `(3 × 10) + 4 = 34`

All random number generators (`random`, `numpy`, `torch`, `DataLoader` shuffling, dataset sampling, and patch-shuffling permutation) were seeded with `34`.

---

## 4. Dataset Description
A balanced 4-class subset of **CIFAR-10** (`32×32` RGB images) was constructed:
- **Classes:** `Airplane (0)`, `Automobile (1)`, `Bird (2)`, `Cat (3)`
- **Training Set:** **2,000 images** (**500 images per class**)
- **Testing Set:** **500 images** (**125 images per class**)
- **Preprocessing:** Converted to PyTorch tensors (`[0, 1]`) and normalized channel-wise using CIFAR-10 statistics (`mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)`).

---

## 5. Model Architectures

### Model A — Standard CNN
- **Block 1:** `Conv2d(3 → 32, kernel=3×3, padding=1)` → `ReLU` → `MaxPool2d(2×2)` (`32×32 → 16×16`)
- **Block 2:** `Conv2d(32 → 64, kernel=3×3, padding=1)` → `ReLU` → `MaxPool2d(2×2)` (`16×16 → 8×8`)
- **Block 3:** `Conv2d(64 → 128, kernel=3×3, padding=1)` → `ReLU` → `MaxPool2d(2×2)` (`8×8 → 4×4`)
- **Classification Head:** `Flatten()` → `Linear(2048 → 4)`
- **Total Trainable Parameters:** **101,444**

### Model B — Mini Vision Transformer (ViT)
- **Input Image Size:** `32 × 32 × 3`
- **Patch Embedding:** `Conv2d(3 → 32, kernel=4×4, stride=4)` → **64 patch tokens** (`8 × 8`), each of dimension `D = 32`
- **Tokens:** Learnable `[CLS]` token (`1 × 32`) prepended to 64 patch tokens + learnable positional embeddings (`65 × 32`), dropout `0.1`
- **Transformer Encoder:** `2` Pre-LN Transformer Encoder blocks, `2` attention heads, `GELU` activation, MLP hidden dimension `128` (`4 × D`)
- **Classification Head:** `LayerNorm(32)` → `Linear(32 → 4)` on the `[CLS]` token
- **Total Trainable Parameters:** **29,284**

---

## 6. Experimental Methodology & Training Configuration
- **Training Dataset:** Original, unshuffled 2,000-image training set (no augmentation, no shuffled training)
- **Epochs:** Exactly **10 epochs** per model
- **Batch Size:** `64`
- **Loss Function:** `CrossEntropyLoss`
- **Optimizers:**
  - Model A (CNN): `Adam(lr=1e-3)`
  - Model B (Mini-ViT): `AdamW(lr=2e-3, weight_decay=1e-4)`
- **Execution Hardware:** CPU (`PyTorch 2.14.0+cpu`)
- **Corrupted Test Set (Patch-Shuffled):** Each `32×32` test image was partitioned into a `4×4` grid of 16 spatial blocks (`8×8` pixels each) and permuted with a reproducible random permutation (`seed = 34`). Both models were evaluated without retraining.

---

## 7. Experimental Results

### Required Comparison Table

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 29,284 |
| Training Time (10 Epochs) | 31.15 s | 53.26 s |
| Accuracy on Original Test Set (%) | 74.00% | 69.40% |
| Accuracy on Patch-Shuffled Test Set (%) | 52.20% | 63.80% |
| Accuracy Drop (Δ%) | 21.80% | 5.60% |

---

## 8. Visualizations

### Training Loss Curves
![Training Loss Curves](../results/figures/training_loss.png)

### Training Accuracy Curves
![Training Accuracy Curves](../results/figures/training_accuracy.png)

### Sample Original vs. Patch-Shuffled Images
![Sample Patch Shuffling](../results/figures/sample_patch_shuffling.png)

### Original vs. Patch-Shuffled Accuracy Comparison
![Accuracy Comparison](../results/figures/accuracy_comparison.png)

### Accuracy Drop Comparison
![Accuracy Drop](../results/figures/accuracy_drop.png)

### Confusion Matrices
![CNN Confusion Matrix](../results/figures/cnn_confusion_matrix.png)
![Mini-ViT Confusion Matrix](../results/figures/vit_confusion_matrix.png)

---

## 9. Comparative Analysis

1. **Which architecture performs better on original images?**  
   **Model A (CNN)** achieves higher accuracy on the original test set (**74.00%** vs. **69.40%** for Mini-ViT), and converges faster during training (reaching **85.65%** training accuracy at Epoch 10 compared to **68.10%** for Mini-ViT). Because the dataset contains only 2,000 training images, the CNN's built-in spatial inductive biases (local `3×3` receptive fields and translation equivariance) allow it to extract discriminative edges, textures, and local object parts efficiently without needing massive data.

2. **Which architecture suffers a greater accuracy drop?**  
   **Model A (CNN)** suffers a substantially larger accuracy drop under `4×4` patch shuffling: **21.80%** (falling from **74.00%** to **52.20%**), whereas **Model B (Mini-ViT)** drops by only **5.60%** (from **69.40%** to **63.80%**), outperforming the CNN on the corrupted test set by **11.60 percentage points**.

3. **How does patch shuffling affect CNN and ViT differently?**  
   - **CNN:** Although local `3×3` filters still operate within each `8×8` block, three `2×2` max-pooling stages reduce the feature map to `4×4`—meaning each `8×8` input block maps directly to a single spatial cell in the final `4×4` feature grid before `Flatten() → Linear(2048, 4)`. Permuting the `8×8` blocks scrambles the spatial coordinates expected by the linear classification head and introduces artificial boundary edges between adjacent blocks.
   - **Mini-ViT:** Each `8×8` block contains four intact `4×4` patches. Because global self-attention compares all 64 patch tokens pairwise regardless of spatial distance, the transformer can still aggregate class-discriminative local patch features even when blocks are relocated, resulting in much higher resilience (**5.60%** drop).

4. **What do the results reveal about spatial structure and inductive bias?**  
   Strong spatial inductive bias helps CNNs generalize better in **low-data regimes** on intact images, but rigid spatial pooling + flattened linear heads make them sensitive to global block permutation. Conversely, Mini-ViT's **global self-attention** is more permutation-tolerant across blocks, at the cost of slower convergence on small datasets when trained from scratch (`29,284` parameters, `53.26 s` CPU training time vs. `31.15 s` for CNN).

---

## 10. Conclusion
In this empirical comparison on a 2,000-image CIFAR-10 subset (seed `34`), **Model A (Standard CNN)** achieved superior baseline accuracy (**74.00%** vs. **69.40%**) and faster training (**31.15 s** vs. **53.26 s**), demonstrating the advantage of convolutional inductive biases in small-data regimes. However, under `4×4` spatial block shuffling, **Model B (Mini-ViT)** proved markedly more robust, experiencing only a **5.60%** accuracy drop compared to **21.80%** for the CNN.
