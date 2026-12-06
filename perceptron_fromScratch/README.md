# Perceptron from Scratch — Raisin Classification


A complete, from-scratch implementation of a binary **Perceptron** classifier built using only **NumPy**, trained and evaluated on the **UCI Raisin Dataset** to distinguish between **Kecimen** and **Besni** raisin varieties.

---

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Mathematical Formulation](#mathematical-formulation)
- [Implementation Highlights](#implementation-highlights)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)

---

## Overview
This project builds a single-layer binary Perceptron without relying on high-level machine learning estimators. It covers the end-to-end workflow:
1. Loading and inspecting tabular morphological data.
2. Stratified train/test splitting (`80%` train / `20%` test).
3. Feature standardization using training-set statistics (`mean` and `std`).
4. Training a custom `Perceptron` class with epoch-level shuffling and best-weight tracking.
5. Evaluating accuracy, inspecting learned feature weights, and testing single-sample inference.

---

## Dataset
**Source:** [UCI Machine Learning Repository — Raisin Dataset](https://archive.ics.uci.edu/dataset/850/raisin)

* **Samples:** 900 raisin grains (balanced: **450 Kecimen** (`1`) and **450 Besni** (`0`)).
* **Features (7 morphological attributes):**
  1. `Area` — Number of pixels within the boundaries of the raisin.
  2. `MajorAxisLength` — Length of the main axis of the ellipse enclosing the raisin.
  3. `MinorAxisLength` — Length of the small axis of the ellipse enclosing the raisin.
  4. `Eccentricity` — Measure of how elongated the ellipse is.
  5. `ConvexArea` — Number of pixels of the smallest convex shell enclosing the raisin.
  6. `Extent` — Ratio of the region formed by the raisin to the total pixels in the bounding box.
  7. `Perimeter` — Distance between the boundaries of the raisin and the pixels around it.

---

## Mathematical Formulation

### 1. Linear Combination & Step Activation
For an input feature vector $x \in \mathbb{R}^7$, weight vector $w \in \mathbb{R}^7$, and bias $b \in \mathbb{R}$:

$$z = w \cdot x + b$$

$$\hat{y} = f(z) = \begin{cases} 1 & \text{if } z \ge 0 \quad (\text{Kecimen}) \\ 0 & \text{if } z < 0 \quad (\text{Besni}) \end{cases}$$

### 2. Perceptron Learning Rule
Weights and bias are initialized to zero ($w = \mathbf{0}, \, b = 0$). For each misclassified sample where $y \neq \hat{y}$:

$$w \leftarrow w + \eta (y - \hat{y}) x$$

$$b \leftarrow b + \eta (y - \hat{y})$$

where $\eta$ is the learning rate (`lr = 0.1`).

### 3. Why MSE Is Not Used Here
A classic Perceptron uses a hard step function $\hat{y} \in \{0, 1\}$, which is flat almost everywhere and non-differentiable at $z = 0$. Because $\frac{\partial \hat{y}}{\partial z} = 0$ almost everywhere, gradient descent on Mean Squared Error (MSE) produces zero gradients instead of updating the decision boundary. Consequently, the Perceptron updates directly from the classification error $(y - \hat{y})$.

---

## Implementation Highlights
* **Reproducible Shuffling:** Each epoch shuffles training indices via `np.random.default_rng(random_state).permutation(n_samples)` so the model does not memorize row order.
* **Best-Weights Tracking:** Because real-world tabular features overlap and are not 100% linearly separable, `fit()` tracks the highest training accuracy (`best_acc`) across epochs and restores the best weights (`best_w`, `best_b`) at completion.
* **Leak-Free Standardization:** `mean` and `std` are computed strictly on `X_train` and applied to both `X_train` and `X_test`.

---

## Results

### Classification Accuracy (`lr=0.1`, `n_iter=100`, `random_state=42`)
| Split | Samples | Accuracy |
| :--- | :---: | :---: |
| **Train** | 720 | **87.0%** (`0.87`) |
| **Test** | 180 | **83.0%** (`0.83`) |

### Learned Parameters (on Standardized Features)
| Feature | Learned Weight |
| :--- | :---: |
| `Area` | `-0.8153` |
| `MajorAxisLength` | `+0.5130` |
| `MinorAxisLength` | `+0.5769` |
| `Eccentricity` | `-0.0359` |
| `ConvexArea` | `+0.1657` |
| `Extent` | `+0.0402` |
| `Perimeter` | `-1.2356` |
| **Bias ($b$)** | **`-0.0000`** |

### Sample Predictions
* **Sample `344`:** Actual = `Kecimen` | Predicted = `Kecimen (1)`
* **Sample `777`:** Actual = `Besni` | Predicted = `Besni (0)`

---

### Usage
1. Download `Raisin_Dataset.xlsx` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/850/raisin).
2. Update the dataset path in the notebook:
   ```python
   raisin = pd.read_excel("path/to/Raisin_Dataset.xlsx")
   ```
3. Run all cells in the notebook to train the Perceptron, inspect learned weights, and evaluate predictions.

---

## Project Structure
```text
├── Perceptron_fromScratch.ipynb   # Main Jupyter/Colab notebook with implementation & experiments
└── README.md                       # Project documentation
```
## Author: REGUI Yassine 