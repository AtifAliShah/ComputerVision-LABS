# LAB 13: Vision Transformer (ViT) vs. CNN

**Topic:** Inductive Bias, Patch Shuffling & Self-Attention Dynamics  
**Course:** Deep Learning & Computer Vision Laboratory  
**Author:** Atif Ali Shah  
**Student ID:** FA23-BAI-004 (`d1 = 3`, `d2 = 4`, `seed = 34`)  
**Repository:** [AtifAliShah/ComputerVision-LABS](https://github.com/AtifAliShah/ComputerVision-LABS)

---

## 📋 Overview
This laboratory implements **Part 1 (Coding & Empirical Comparison)** comparing a **Standard 3-Layer CNN** and a **Mini Vision Transformer (ViT)** trained from scratch in PyTorch on a balanced 4-class subset of **CIFAR-10** (`Airplane`, `Automobile`, `Bird`, `Cat`). Both models are trained on unshuffled images for 10 epochs and evaluated on both **Original** and **4×4 Patch-Shuffled** (`8×8` spatial blocks) test sets.

---

## 🛠️ Technologies Used
- **Language:** Python 3.13.9
- **Deep Learning:** `torch`, `torchvision`
- **Data & Metrics:** `numpy`, `pandas`, `scikit-learn`
- **Visualization:** `matplotlib`, `seaborn`
- **Notebook:** `jupyter`, `nbformat`, `nbconvert`

---

## 📁 Folder Structure
```text
lab-13/
│
├── Lab13_ViT_vs_CNN.ipynb             # Executed, reproducible Jupyter Notebook
├── README.md                          # Assignment overview, setup & results
├── requirements.txt                   # Python dependencies
│
├── report/
│   └── Lab13_Report.md                # Full empirical lab report
│
└── results/
    ├── figures/
    │   ├── training_loss.png
    │   ├── training_accuracy.png
    │   ├── accuracy_comparison.png
    │   ├── accuracy_drop.png
    │   ├── sample_patch_shuffling.png
    │   ├── cnn_confusion_matrix.png
    │   └── vit_confusion_matrix.png
    │
    └── models/
        ├── cnn_model.pth
        └── vit_model.pth
```

---

## ⚡ Execution Instructions
1. Navigate to the `lab-13` directory and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Jupyter Notebook end-to-end:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace Lab13_ViT_vs_CNN.ipynb
   ```
   Or open `Lab13_ViT_vs_CNN.ipynb` in Jupyter / VS Code and run all cells.

---

## 📊 Experimental Results Summary (Seed = 34)

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 29,284 |
| Training Time (10 Epochs) | 31.15 s | 53.26 s |
| Accuracy on Original Test Set (%) | 74.00% | 69.40% |
| Accuracy on Patch-Shuffled Test Set (%) | 52.20% | 63.80% |
| Accuracy Drop (Δ%) | 21.80% | 5.60% |

- **Original Test Set:** CNN outperforms Mini-ViT (**74.00%** vs. **69.40%**) due to local spatial inductive bias in the 2,000-image small-data regime.
- **Patch-Shuffled Test Set:** Mini-ViT is significantly more resilient to `4×4` block permutation (**5.60%** drop vs. **21.80%** drop for CNN) because global self-attention aggregates patch representations across arbitrary spatial locations.

See [report/Lab13_Report.md](report/Lab13_Report.md) for full visualizations and analysis.
