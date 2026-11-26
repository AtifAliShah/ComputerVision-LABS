# Lab 12 Report — CNN Feature Visualization, Parameter Audit & Critical Analysis

**Course:** Deep Learning & Computer Vision  
**Student:** Atif Ali Shah  
**Registration / Roll No.:** FA23-BAI-004  
**Degree Program:** BS Artificial Intelligence  
**Repository:** [AtifAliShah/ComputerVision-LABS](https://github.com/AtifAliShah/ComputerVision-LABS)  
**Deliverable Path:** `lab-12/Lab12_Report.md`

---

## Abstract
This laboratory investigates the internal feature-transformation mechanics and architectural scaling laws of Convolutional Neural Networks (CNNs). In **Part I**, a high-contrast $256\times 256$ architectural facade image is convolved independently with five custom $3\times 3$ spatial kernels (Horizontal Edge, Vertical Edge, Sharpen, Gaussian Blur, and Emboss) and traced across four sequential stages: Raw Convolution (Stage A), Post-ReLU Activation (Stage B), $2\times 2$ Max Pooling (Stage C), and $2\times 2$ Average Pooling (Stage D). In **Part II**, two competing CNN architectures—**Model A ($3\times 3$, MaxPool)** and **Model B ($5\times 5$, AvgPool)**—are implemented in TensorFlow/Keras and audited manually, confirming exact agreement ($710$ vs. $1,750$ trainable parameters, a **+146.48%** increase). In **Part III**, five critical-thinking viva defense questions are answered with formal mathematical proofs, numerical $2\times 2$ patch demonstrations, and direct empirical evidence from the generated feature maps.

---

## 1. Part I — CNN Filter Pipeline & Visualization

### 1.1 Input Image & Five Custom 3×3 Kernels
A reproducible $256\times 256$ grayscale architectural facade image (`results/figures/input_architectural_image.png`) was constructed to exhibit horizontal floor slabs and cornices, vertical structural columns and window mullions, diagonal pediment rooflines and cast shadows, subtle masonry texture, and a vertical sky gradient (`[235 -> 175]`).

![Input Architectural Image](results/figures/input_architectural_image.png)

The five $3\times 3$ convolution kernels (`results/figures/kernels_visualization.png`) are defined as:

1. **Horizontal Edge Detector (Sobel):**
   $$K_{\text{horiz}} = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$
   *(Detects horizontal edges via vertical intensity differences: $I_{\text{below}} - I_{\text{above}}$.)*
2. **Vertical Edge Detector (Sobel):**
   $$K_{\text{vert}} = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$$
   *(Detects vertical edges via horizontal intensity differences: $I_{\text{right}} - I_{\text{left}}$.)*
3. **Sharpen Kernel:**
   $$K_{\text{sharp}} = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$$
4. **Gaussian Blur Kernel ($3\times 3$):**
   $$K_{\text{blur}} = \frac{1}{16}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix}$$
5. **Emboss Kernel:**
   $$K_{\text{emboss}} = \begin{bmatrix} -2 & -1 & 0 \\ -1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix}$$

![Kernels Visualization](results/figures/kernels_visualization.png)

### 1.2 Unified 5×4 Pipeline Visualization & Quantitative Statistics
Every kernel was applied independently using `cv2.filter2D` in `CV_32F` (Stage A), followed by $\text{ReLU}(x) = \max(0, x)$ (Stage B), $2\times 2$ stride-2 Max Pooling (Stage C), and $2\times 2$ stride-2 Average Pooling (Stage D).

![Unified 5x4 CNN Pipeline Grid](results/figures/cnn_5x4_pipeline_grid.png)

| Filter | Stage | Shape | Min | Max | Mean | Std | Zeroed (%) | Negative (%) |
|:---|:---|:---:|---:|---:|---:|---:|---:|---:|
| **1. Horizontal Edge** | Stage A: Raw Conv | 256×256 | -823.20 | 740.00 | -5.78 | 189.68 | 36.75% | 45.25% |
| **1. Horizontal Edge** | Stage B: Post-ReLU | 256×256 | 0.00 | 740.00 | 30.41 | 117.94 | **81.99%** | 0.00% |
| **1. Horizontal Edge** | Stage C: MaxPool (2×2) | 128×128 | 0.00 | 740.00 | 60.15 | 163.67 | 72.60% | 0.00% |
| **1. Horizontal Edge** | Stage D: AvgPool (2×2) | 128×128 | 0.00 | 581.25 | 30.41 | 85.68 | 72.60% | 0.00% |
| **2. Vertical Edge** | Stage A: Raw Conv | 256×256 | -740.00 | 783.20 | 0.00 | 177.63 | 79.31% | 9.71% |
| **2. Vertical Edge** | Stage B: Post-ReLU | 256×256 | 0.00 | 783.20 | 33.14 | 115.76 | **89.02%** | 0.00% |
| **2. Vertical Edge** | Stage C: MaxPool (2×2) | 128×128 | 0.00 | 783.20 | 50.20 | 139.80 | 82.51% | 0.00% |
| **2. Vertical Edge** | Stage D: AvgPool (2×2) | 128×128 | 0.00 | 741.60 | 33.14 | 102.21 | 82.51% | 0.00% |
| **3. Sharpen** | Stage A: Raw Conv | 256×256 | -470.00 | 705.00 | 158.19 | 122.90 | 0.00% | 10.46% |
| **3. Sharpen** | Stage B: Post-ReLU | 256×256 | 0.00 | 705.00 | 168.56 | 101.65 | 10.46% | 0.00% |
| **3. Sharpen** | Stage C: MaxPool (2×2) | 128×128 | 0.00 | 705.00 | 201.31 | 108.92 | 0.05% | 0.00% |
| **3. Sharpen** | Stage D: AvgPool (2×2) | 128×128 | 0.00 | 453.75 | 168.56 | 81.49 | 0.05% | 0.00% |
| **4. Gaussian Blur** | Stage A: Raw Conv | 256×256 | 17.00 | 240.00 | 158.19 | 67.04 | 0.00% | 0.00% |
| **4. Gaussian Blur** | Stage B: Post-ReLU | 256×256 | 17.00 | 240.00 | 158.19 | 67.04 | 0.00% | 0.00% |
| **4. Gaussian Blur** | Stage C: MaxPool (2×2) | 128×128 | 24.89 | 240.00 | 166.20 | 62.35 | 0.00% | 0.00% |
| **4. Gaussian Blur** | Stage D: AvgPool (2×2) | 128×128 | 20.48 | 240.00 | 158.19 | 65.66 | 0.00% | 0.00% |
| **5. Emboss** | Stage A: Raw Conv | 256×256 | -674.59 | 980.00 | 153.85 | 207.62 | 0.02% | 11.31% |
| **5. Emboss** | Stage B: Post-ReLU | 256×256 | 0.00 | 980.00 | 187.19 | 140.37 | 11.34% | 0.00% |
| **5. Emboss** | Stage C: MaxPool (2×2) | 128×128 | 0.00 | 980.00 | 229.49 | 164.73 | 5.13% | 0.00% |
| **5. Emboss** | Stage D: AvgPool (2×2) | 128×128 | 0.00 | 720.24 | 187.19 | 115.79 | 5.13% | 0.00% |

---

## 2. Part II — Architectural Comparison & Parameter Audit

### 2.1 Documented Architectural Assumptions
For any architectural details not explicitly fixed in the assignment table:
- **Convolution Padding:** `padding='same'` (parameter count depends only on $K_h, K_w, C_{\text{in}}, C_{\text{out}}$, not padding).
- **Activation:** `ReLU` after each `Conv2D` layer.
- **Pooling Placement:** $2\times 2$ stride-2 pooling is placed after both `Conv1` and `Conv2` before `GlobalAveragePooling2D` (both pooling and GAP layers contribute **0 trainable parameters**).

### 2.2 Step-by-Step Manual Parameter Calculations
Using the standard formulas:
$$\text{Params}_{\text{conv}} = (K_h \times K_w \times C_{\text{in}} + 1) \times C_{\text{out}}, \qquad \text{Params}_{\text{dense}} = (C_{\text{in}} + 1) \times C_{\text{out}}$$

#### Model A — Standard CNN ($3\times 3$, MaxPool)
1. **Conv1 ($3\times 3$, $C_{\text{in}}=3 \rightarrow C_{\text{out}}=5$):**
   $$(3 \times 3 \times 3 + 1) \times 5 = (27 + 1) \times 5 = 28 \times 5 = \mathbf{140}$$
2. **MaxPool1 ($2\times 2$, stride 2):** $\mathbf{0}$
3. **Conv2 ($3\times 3$, $C_{\text{in}}=5 \rightarrow C_{\text{out}}=10$):**
   $$(3 \times 3 \times 5 + 1) \times 10 = (45 + 1) \times 10 = 46 \times 10 = \mathbf{460}$$
4. **MaxPool2 ($2\times 2$, stride 2) + GlobalAveragePooling2D:** $\mathbf{0}$
5. **Dense Output ($C_{\text{in}}=10 \rightarrow C_{\text{out}}=10$):**
   $$(10 + 1) \times 10 = 11 \times 10 = \mathbf{110}$$
- **Total Trainable Parameters (Model A):** $140 + 460 + 110 = \mathbf{710}$.

#### Model B — Large Kernel CNN ($5\times 5$, AvgPool)
1. **Conv1 ($5\times 5$, $C_{\text{in}}=3 \rightarrow C_{\text{out}}=5$):**
   $$(5 \times 5 \times 3 + 1) \times 5 = (75 + 1) \times 5 = 76 \times 5 = \mathbf{380}$$
2. **AvgPool1 ($2\times 2$, stride 2):** $\mathbf{0}$
3. **Conv2 ($5\times 5$, $C_{\text{in}}=5 \rightarrow C_{\text{out}}=10$):**
   $$(5 \times 5 \times 5 + 1) \times 10 = (125 + 1) \times 10 = 126 \times 10 = \mathbf{1,260}$$
4. **AvgPool2 ($2\times 2$, stride 2) + GlobalAveragePooling2D:** $\mathbf{0}$
5. **Dense Output ($C_{\text{in}}=10 \rightarrow C_{\text{out}}=10$):**
   $$(10 + 1) \times 10 = 11 \times 10 = \mathbf{110}$$
- **Total Trainable Parameters (Model B):** $380 + 1,260 + 110 = \mathbf{1,750}$.

### 2.3 Verification Against `model.summary()`

| Model Configuration | Conv Architecture | Kernel Size | Pooling Type | Manual Count | Keras Output | Match |
|:---|:---|:---:|:---|---:|---:|:---:|
| **Model A (Standard)** | Conv1: 5 filters, Conv2: 10 filters | $3\times 3$ | Max Pooling ($2\times 2$, stride 2) | **710** | **710** | ✅ Exact |
| **Model B (Large Kernel)** | Conv1: 5 filters, Conv2: 10 filters | $5\times 5$ | Avg Pooling ($2\times 2$, stride 2) | **1,750** | **1,750** | ✅ Exact |

*(Full Keras summaries are archived in `results/model_summaries/model_a_summary.txt` and `results/model_summaries/model_b_summary.txt`.)*

![Parameter Audit Chart](results/figures/parameter_audit_chart.png)

---

## 3. Part III — Critical Thinking & Viva Defense Questions

### Question 1 — The ReLU "Blackout" Effect & Activation Alternatives
**Observation in Our 5×4 Grid (Rows 1 & 2, Columns A & B):**
- In **Row 1 (Horizontal Edge, Stage A)**, **45.25%** of pixels hold negative values (down to `-823.20`, shown in blue). Specifically, the **top edges of the dark recessed windows** (where bright concrete `185` transitions down into dark window frames `25`), the **upper outer roofline of the pediment**, and the **top edges of the bright floor slabs** (Wait: bright sky/facade `185` above a bright slab `240` is positive, whereas transitioning from a bright slab `240` down to a dark shadow `45` yields $45 - 240 < 0$, i.e., negative!). In **Stage B (Post-ReLU)**, all **45.25%** negative pixels collapse to `0`, raising the total zeroed fraction from `36.75%` to **81.99%**—turning those top/upper-transition boundaries completely black.
- In **Row 2 (Vertical Edge, Stage A)**, **9.71%** of pixels are negative (down to `-740.00`, blue), corresponding to **left-hand boundaries of dark windows and right-hand boundaries of bright columns** (bright-to-dark left-to-right transitions where $I_{\text{right}} - I_{\text{left}} < 0$). After ReLU (Stage B), **89.02%** of the feature map becomes completely black (`0`).
- **Mathematical Reason:** Sobel kernels are zero-sum ($\sum K = 0$) directional derivative operators. Whenever intensity decreases along the kernel's positive axis ($I_{\text{pos}} < I_{\text{neg}}$), the dot product $Z = \sum K_{i,j} I_{i,j}$ is strictly negative, and $\text{ReLU}(Z) = \max(0, Z) = 0$ discards the opposite-polarity edge.

**Replacing ReLU with Leaky ReLU ($\alpha = 0.1$) vs. Sigmoid (`results/figures/q1_activation_comparison.png`):**
- **Leaky ReLU ($f(x) = x$ if $x \ge 0$, else $0.1x$):** Eliminates the blackout effect (`0%` forced zeros on negative edges). Negative edge responses in Row 1 (`-823.20` $\rightarrow$ `-82.32`) and Row 2 (`-740.00` $\rightarrow$ `-74.00`) remain non-zero with preserved polarity and non-zero gradient ($0.1$) during backpropagation, preventing "dying ReLU" neurons.
- **Sigmoid ($\sigma(x) = \frac{1}{1 + e^{-x}}$):** Compresses all outputs into $(0, 1)$. Crucially, flat regions where raw convolution is $0$ (sky, uniform concrete) map to $\sigma(0) = 0.5$ (**mid-gray background** instead of black), positive edges approach $1.0$ (white), and negative edges approach $0.0$ (black). However, large-magnitude Sobel responses ($\pm 700$) saturate $\sigma(x)$ to $0$ or $1$ with vanishing gradients ($\sigma'(x) \approx 0$).

![Q1 Activation Comparison](results/figures/q1_activation_comparison.png)

---

### Question 2 — Max Pooling vs. Average Pooling Information Retention
**Comparison in Our 5×4 Grid (Rows 1, 2, 3 — Columns C & D):**
- **Sharpen (Row 3):** Stage B peaks at `705.00` along crisp window frames and pediment outlines. **Stage C (MaxPool)** preserves the exact peak intensity (`Max = 705.00`, `Mean = 201.31`), keeping thin 1–2 pixel high-frequency edge highlights sharp. **Stage D (AvgPool)** washes out those peaks (`Max = 453.75`, a **35.6% drop**; `Mean = 168.56`) because each $2\times 2$ window averages one bright edge pixel with three lower-intensity neighbors.
- **Horizontal & Vertical Edges (Rows 1 & 2):** MaxPool retains exact peak edge strengths (`740.00` and `783.20`), whereas AvgPool attenuates them (`581.25` and `741.60`) and widens/blurs thin mullions (see zoomed crop in `results/figures/q2_pooling_edge_sharpen_and_text.png`).

**Dark Ink Text on Pure White Background (Pixel Values Near 255):**
- **Average Pooling** preserves the dark text strokes far better than Max Pooling!
- **Why:** Dark ink has low pixel intensity (e.g., `15`), while the white background has maximum intensity (`255`). In any $2\times 2$ window containing both a thin dark stroke and white background pixels (e.g., `[15, 255; 255, 255]`), **Max Pooling** outputs $\max(15, 255, 255, 255) = 255$—completely **erasing** the dark stroke! **Average Pooling** outputs $\frac{15 + 255 + 255 + 255}{4} = 195 < 255$, retaining a visible gray trace of the stroke (demonstrated empirically in Row 2 of `q2_pooling_edge_sharpen_and_text.png`).

![Q2 Pooling Comparison](results/figures/q2_pooling_edge_sharpen_and_text.png)

---

### Question 3 — Parameter Explosion & Receptive Field Equivalence
1. **Exact Percentage Increase (Model A $\rightarrow$ Model B):**
   - Total Trainable Parameters: $710 \rightarrow 1,750$ (+$1,040$ parameters):
     $$\frac{1750 - 710}{710} \times 100\% = \frac{1040}{710} \times 100\% = \mathbf{+146.48\%}$$
   - Convolutional Layers Alone: $600 \rightarrow 1,640$ (+$1,040$ parameters):
     $$\frac{1640 - 600}{600} \times 100\% = \mathbf{+173.33\%}$$
2. **Stacked $3\times 3$ Layers Required for a $5\times 5$ Receptive Field:**
   - The effective receptive field of $L$ stacked $3\times 3$ layers (stride 1) is $R = 1 + L \times (3 - 1) = 1 + 2L$.
   - Setting $1 + 2L = 5 \implies L = \mathbf{2\text{ layers}}$ of $3\times 3$ convolutions.
3. **Parameter Savings (with Clearly Stated Channel Assumptions):**
   - **Assumption 1 (Equal input/output channels $C_{\text{in}} = C_{\text{out}} = C$, weights only):**
     - Single $5\times 5$ layer: $5 \times 5 \times C \times C = 25C^2$ weights.
     - Two stacked $3\times 3$ layers: $2 \times (3 \times 3 \times C \times C) = 18C^2$ weights.
     - **Savings:** $25C^2 - 18C^2 = 7C^2$ weights (**28.00% reduction**), plus an extra intermediate ReLU non-linearity.
   - **Assumption 2 (Applied to our Conv2 layer: $C_{\text{in}} = 5 \rightarrow C_{\text{out}} = 10$, including biases):**
     - Single $5\times 5$ Conv2: $(25 \times 5 + 1) \times 10 = \mathbf{1,260}$ parameters.
     - Two stacked $3\times 3$ layers ($5 \rightarrow 5 \rightarrow 10$):
       $(9 \times 5 + 1) \times 5 + (9 \times 5 + 1) \times 10 = 230 + 460 = \mathbf{690}$ parameters.
     - **Savings:** $1,260 - 690 = \mathbf{570\text{ parameters}}$ (**45.24% reduction**).

---

### Question 4 — Operation Commutativity (Order Invariance)
**Verdict:** For `Conv -> ReLU -> MaxPool` vs. `Conv -> MaxPool -> ReLU`, the resulting output tensor is **IDENTICAL**.

**Mathematical Proof:**
$\text{ReLU}(x) = \max(0, x)$ is a **monotonically non-decreasing** function ($a \le b \implies \text{ReLU}(a) \le \text{ReLU}(b)$). For any finite set $S$ (such as a $2\times 2$ pooling window), a monotonically non-decreasing function commutes with the maximum operator:
$$\max_{x \in S} \big(\max(0, x)\big) = \max\Big(0, \max_{x \in S} x\Big)$$

**Numerical Demonstration on $2\times 2$ Sample Patches with Negative Numbers:**
1. **All-Negative Patch** $P_1 = \begin{bmatrix} -5 & -1 \\ -3 & -2 \end{bmatrix}$:
   - `ReLU -> MaxPool`: $\text{ReLU}(P_1) = \begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix} \xrightarrow{\text{MaxPool}} \mathbf{0}$
   - `MaxPool -> ReLU`: $\text{MaxPool}(P_1) = -1 \xrightarrow{\text{ReLU}} \max(0, -1) = \mathbf{0}$
2. **Mixed-Sign Patch** $P_2 = \begin{bmatrix} -4 & 3 \\ -1 & -2 \end{bmatrix}$:
   - `ReLU -> MaxPool`: $\text{ReLU}(P_2) = \begin{bmatrix} 0 & 3 \\ 0 & 0 \end{bmatrix} \xrightarrow{\text{MaxPool}} \mathbf{3}$
   - `MaxPool -> ReLU`: $\text{MaxPool}(P_2) = 3 \xrightarrow{\text{ReLU}} \max(0, 3) = \mathbf{3}$

*(Verified in the notebook across all five $256\times 256$ Stage A tensors: maximum absolute difference = `0.000000`.)*

**Computational Efficiency Implication:**
`Conv -> MaxPool -> ReLU` is **strictly more efficient**: $2\times 2$ stride-2 Max Pooling reduces spatial dimensions by $4\times$ (e.g., $256\times 256 = 65,536$ pixels $\rightarrow$ $128\times 128 = 16,384$ pixels). Applying ReLU *after* MaxPool performs **75% fewer** element-wise comparisons and memory writes while yielding the exact same tensor. *(Note: This commutativity holds for MaxPool, NOT Average Pooling.)*

---

### Question 5 — Diagnosing Filter Redundancy (Debugging Scenario)
If all 5 learned filters in Layer 1 produce nearly identical feature maps after 20 epochs (**filter collapse / symmetry**), two distinct root causes and concrete fixes are:

1. **Root Cause 1 — Symmetric / Degenerate Weight Initialization (e.g., Zero or Constant Initialization):**
   - *Mechanism:* If all 5 filters are initialized identically (e.g., all zeros or identical constants), every filter computes the exact same forward activation, receives the exact same backpropagated gradient, and undergoes identical weight updates forever—symmetry is never broken.
   - *Concrete Fix:* Use variance-scaled random initialization—specifically **He (Kaiming) Normal/Uniform initialization** (`kernel_initializer="he_normal"`) for ReLU networks—to break symmetry across all 5 filters from epoch 0, optionally paired with **Orthogonal Initialization** or **Batch Normalization** to preserve feature diversity.
2. **Root Cause 2 — Excessive Learning Rate Causing Dead ReLUs / Gradient Collapse:**
   - *Mechanism:* A learning rate that is too high causes massive first-step weight/bias updates, pushing pre-activations $Z = W*X + b$ into the strictly negative region for all training inputs. Once $\text{ReLU}(Z) = 0$ everywhere, gradients vanish ($\frac{\partial \text{ReLU}}{\partial Z} = 0$), freezing all affected filters into identical flat zero-output maps (or collapsing them onto the dominant gradient direction).
   - *Concrete Fix:* Reduce the learning rate (e.g., `1e-3` $\rightarrow$ `1e-4` with cosine/warmup schedule), add **Batch Normalization** before ReLU to keep pre-activations centered around zero, and/or switch to **Leaky ReLU ($\alpha = 0.01\text{–}0.1$)** so negative pre-activations retain non-zero gradients.

---

## 4. Conclusions
This laboratory demonstrated both visually and mathematically how spatial convolution kernels, ReLU non-linearities, and pooling operations shape hierarchical CNN representations. The $5\times 4$ pipeline grid confirmed that ReLU induces directional edge sparsity (`81.99%`–`89.02%` zeros on Sobel maps), Max Pooling preserves high-frequency edge peaks while Average Pooling smooths them, and stacking two $3\times 3$ layers achieves the same $5\times 5$ receptive field as a single $5\times 5$ layer with substantial parameter savings (`-146.48%` avoided overhead from Model B to Model A).
