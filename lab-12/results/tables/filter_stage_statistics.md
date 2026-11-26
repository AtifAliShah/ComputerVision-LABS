| Filter                     | Stage                  | Shape   |     Min |    Max |   Mean |    Std |   Zero_Pct (%) |   Neg_Pct (%) |
|:---------------------------|:-----------------------|:--------|--------:|-------:|-------:|-------:|---------------:|--------------:|
| 1. Horizontal Edge (Sobel) | Stage A: Raw Conv      | 256x256 | -823.2  | 740    |  -5.78 | 189.68 |          36.75 |         45.25 |
| 1. Horizontal Edge (Sobel) | Stage B: Post-ReLU     | 256x256 |    0    | 740    |  30.41 | 117.94 |          81.99 |          0    |
| 1. Horizontal Edge (Sobel) | Stage C: MaxPool (2x2) | 128x128 |    0    | 740    |  60.15 | 163.67 |          72.6  |          0    |
| 1. Horizontal Edge (Sobel) | Stage D: AvgPool (2x2) | 128x128 |    0    | 581.25 |  30.41 |  85.68 |          72.6  |          0    |
| 2. Vertical Edge (Sobel)   | Stage A: Raw Conv      | 256x256 | -740    | 783.2  |  -0    | 177.63 |          79.31 |          9.71 |
| 2. Vertical Edge (Sobel)   | Stage B: Post-ReLU     | 256x256 |    0    | 783.2  |  33.14 | 115.76 |          89.02 |          0    |
| 2. Vertical Edge (Sobel)   | Stage C: MaxPool (2x2) | 128x128 |    0    | 783.2  |  50.2  | 139.8  |          82.51 |          0    |
| 2. Vertical Edge (Sobel)   | Stage D: AvgPool (2x2) | 128x128 |    0    | 741.6  |  33.14 | 102.21 |          82.51 |          0    |
| 3. Sharpen                 | Stage A: Raw Conv      | 256x256 | -470    | 705    | 158.19 | 122.9  |           0    |         10.46 |
| 3. Sharpen                 | Stage B: Post-ReLU     | 256x256 |    0    | 705    | 168.56 | 101.65 |          10.46 |          0    |
| 3. Sharpen                 | Stage C: MaxPool (2x2) | 128x128 |    0    | 705    | 201.31 | 108.92 |           0.05 |          0    |
| 3. Sharpen                 | Stage D: AvgPool (2x2) | 128x128 |    0    | 453.75 | 168.56 |  81.49 |           0.05 |          0    |
| 4. Gaussian Blur           | Stage A: Raw Conv      | 256x256 |   17    | 240    | 158.19 |  67.04 |           0    |          0    |
| 4. Gaussian Blur           | Stage B: Post-ReLU     | 256x256 |   17    | 240    | 158.19 |  67.04 |           0    |          0    |
| 4. Gaussian Blur           | Stage C: MaxPool (2x2) | 128x128 |   24.89 | 240    | 166.2  |  62.35 |           0    |          0    |
| 4. Gaussian Blur           | Stage D: AvgPool (2x2) | 128x128 |   20.48 | 240    | 158.19 |  65.66 |           0    |          0    |
| 5. Emboss                  | Stage A: Raw Conv      | 256x256 | -674.59 | 980    | 153.85 | 207.62 |           0.02 |         11.31 |
| 5. Emboss                  | Stage B: Post-ReLU     | 256x256 |    0    | 980    | 187.19 | 140.37 |          11.34 |          0    |
| 5. Emboss                  | Stage C: MaxPool (2x2) | 128x128 |    0    | 980    | 229.49 | 164.73 |           5.13 |          0    |
| 5. Emboss                  | Stage D: AvgPool (2x2) | 128x128 |    0    | 720.24 | 187.19 | 115.79 |           5.13 |          0    |