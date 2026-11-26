# LAB 12: CNN Feature Visualization, Parameter Audit & Critical Analysis

**Course:** Deep Learning & Computer Vision  
**Author:** Atif Ali Shah  
**Student ID:** FA23-BAI-004  
**Degree:** BS Artificial Intelligence  
**Repository:** [AtifAliShah/ComputerVision-LABS](https://github.com/AtifAliShah/ComputerVision-LABS)  
**Lab Folder:** [lab-12](https://github.com/AtifAliShah/ComputerVision-LABS/tree/main/lab-12)  

---

## 📋 Laboratory Overview & Objective
This laboratory constructs an end-to-end visual inspection and architectural audit pipeline for Convolutional Neural Networks (CNNs):
1. **Part I — CNN Filter Pipeline & Visualization:** Implements five custom $3\times 3$ spatial convolution kernels and traces a high-contrast $256\times 256$ architectural facade image independently through four sequential stages:
   - **Stage A:** Raw Convolution Output ($I * K$)
   - **Stage B:** Post-ReLU Activation ($\text{ReLU}(x) = \max(0, x)$)
   - **Stage C:** Max Pooling ($2\times 2$, stride 2)
   - **Stage D:** Average Pooling ($2\times 2$, stride 2)
2. **Part II — CNN Architecture & Parameter Audit:** Implements **Model A (Standard $3\times 3$ CNN)** and **Model B (Large Kernel $5\times 5$ CNN)** in TensorFlow/Keras, performs step-by-step manual parameter counts, verifies them against `model.summary()`, and analyzes receptive field equivalence.
3. **Part III — Critical Thinking & Viva Defense:** Provides mathematically grounded, evidence-backed answers to all five viva defense questions referencing exact rows, columns, and pixel statistics from the generated feature maps.

---

## 🛠️ Technologies & Libraries Used
- **Language:** Python 3.13.9
- **Numerical & Image Processing:** `numpy`, `opencv-python`
- **Deep Learning Framework:** `tensorflow`, `keras`
- **Data & Tables:** `pandas`
- **Visualization:** `matplotlib`
- **Interactive Notebook:** `jupyter`, `nbformat`, `nbconvert`

---

## 📁 Repository Structure
```text
lab-12/
│
├── Lab12_CNN_Visualization.ipynb          # Executed, reproducible Jupyter Notebook
├── README.md                              # Lab overview, methodology & execution guide
├── Lab12_Report.md                        # Full academic report, math proofs & Viva Q&A
├── requirements.txt                       # Lab-specific dependencies
│
└── results/
    ├── figures/
    │   ├── input_architectural_image.png        # 256x256 high-contrast architectural input
    │   ├── kernels_visualization.png            # Visual heatmap of the 5 custom 3x3 kernels
    │   ├── cnn_5x4_pipeline_grid.png            # Unified 5x4 filter x stage comparison grid
    │   ├── q1_activation_comparison.png         # ReLU vs Leaky ReLU (0.1) vs Sigmoid
    │   ├── q2_pooling_edge_sharpen_and_text.png # MaxPool vs AvgPool & dark-text retention
    │   └── parameter_audit_chart.png            # Model A vs Model B parameter comparison
    │
    ├── tables/
    │   ├── filter_stage_statistics.csv          # Min, Max, Mean, Std, Zero% per stage
    │   ├── filter_stage_statistics.md
    │   ├── parameter_audit_comparison.csv       # Manual vs Keras parameter audit
    │   └── parameter_audit_comparison.md
    │
    └── model_summaries/
        ├── model_a_summary.txt                  # Keras model.summary() for Model A
        └── model_b_summary.txt                  # Keras model.summary() for Model B
```

---

## 🔬 Part I: Five Custom 3×3 Kernels & Four-Stage Pipeline

| # | Kernel Name | Mathematical Role | Stage A Range | Stage B Zeroed (%) |
|:-:|:---|:---|---:|---:|
| 1 | **Horizontal Edge (Sobel)** | Detects horizontal edges (vertical intensity gradient) | `[-823.20, 740.00]` | `81.99%` |
| 2 | **Vertical Edge (Sobel)** | Detects vertical edges (horizontal intensity gradient) | `[-740.00, 783.20]` | `89.02%` |
| 3 | **Sharpen** | Amplifies high-frequency edges and textures | `[-470.00, 705.00]` | `10.46%` |
| 4 | **Gaussian Blur** | Low-pass smoothing ($\sum w = 1$) | `[17.00, 240.00]` | `0.00%` |
| 5 | **Emboss** | Directional 3D relief along diagonal gradient | `[-674.59, 980.00]` | `11.34%` |

### Unified 5×4 Visualization Grid
![Unified 5x4 CNN Pipeline Grid](results/figures/cnn_5x4_pipeline_grid.png)

---

## 🏗️ Part II: CNN Architecture Comparison & Parameter Audit

Both models process **$32\times 32\times 3$ RGB** inputs, followed by `GlobalAveragePooling2D` and a **10-class `Dense`** output layer.
Using $\text{Params}_{\text{conv}} = (K_h \times K_w \times C_{\text{in}} + 1) \times C_{\text{out}}$:

| Model Configuration | Conv Architecture | Kernel Size | Pooling Type | Manual Count | Keras Output | Match |
|:---|:---|:---:|:---|---:|---:|:---:|
| **Model A (Standard)** | Conv1: 5 filters, Conv2: 10 filters | $3\times 3$ | Max Pooling ($2\times 2$, stride 2) | **710** | **710** | ✅ |
| **Model B (Large Kernel)** | Conv1: 5 filters, Conv2: 10 filters | $5\times 5$ | Avg Pooling ($2\times 2$, stride 2) | **1,750** | **1,750** | ✅ |

- **Total Parameter Increase (Model A $\rightarrow$ Model B):** $+1,040$ parameters (**+146.48%**).
- **Convolutional-Only Parameter Increase:** $600 \rightarrow 1,640$ (**+173.33%**).
- **Receptive Field Equivalence:** **2 stacked $3\times 3$ layers** match a single $5\times 5$ receptive field ($1 + 2\times(3-1) = 5$) while saving **28%** of weight parameters for equal channel counts ($18C^2$ vs. $25C^2$).

---

## 🧠 Part III: Critical Analysis & Viva Defense Summary
Detailed mathematical proofs, numerical $2\times 2$ patch demonstrations, and visual evidence for all five questions are documented in [Lab12_Report.md](Lab12_Report.md):
1. **ReLU Blackout Effect:** Negative Sobel responses (bright-to-dark transitions) are zeroed out (`81.99%`–`89.02%` zeroed pixels); Leaky ReLU ($\alpha=0.1$) preserves negative edge polarity, while Sigmoid maps zero responses to $0.5$ (gray background).
2. **Max vs. Average Pooling:** MaxPool preserves sharp edge peaks (740 / 783.2), whereas AvgPool attenuates them (581.25 / 741.6). Conversely, for **dark text on a white (255) background**, **Average Pooling** preserves strokes better because MaxPool selects 255 and erases thin dark strokes.
3. **Parameter Explosion & Receptive Field:** $+146.48\%$ total increase; 2 stacked $3\times 3$ layers match a $5\times 5$ receptive field with $28\%$ weight savings.
4. **Operation Commutativity:** `Conv -> ReLU -> MaxPool` and `Conv -> MaxPool -> ReLU` produce **identical** tensors (verified to `0.000000` max difference across all 5 feature maps), and `MaxPool -> ReLU` saves $75\%$ of ReLU evaluations.
5. **Filter Redundancy (Collapse):** Diagnosed via symmetric weight initialization / excessive learning rate & dead ReLUs, fixed with He/Kaiming initialization, learning-rate warmup/reduction, BatchNorm, and Leaky ReLU.

---

## 🚀 How to Run the Notebook
```bash
git clone https://github.com/AtifAliShah/ComputerVision-LABS.git
cd ComputerVision-LABS/lab-12
pip install -r requirements.txt
jupyter notebook Lab12_CNN_Visualization.ipynb
```
Or execute non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace Lab12_CNN_Visualization.ipynb
```
