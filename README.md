# Arabic Handwritten Character Recognition using Convolutional Neural Networks

## Project Overview

This project implements a deep Convolutional Neural Network (CNN) for recognizing handwritten Arabic characters. The system achieves high accuracy in classifying 28 different Arabic letters from grayscale images using advanced deep learning techniques.

**Dataset**: Arabic Handwritten Characters Dataset
- **Source**: [Kaggle - Arabic Handwritten Characters Dataset](https://www.kaggle.com/datasets/mloey1/ahcd1)
- **Training Set**: 13,440 images (32×32 pixels)
- **Test Set**: 3,360 images (32×32 pixels)
- **Classes**: 28 Arabic letters
- **Format**: Grayscale images

## Project Workflow

1. **Problem Definition** - Define the multi-class classification task for Arabic characters
2. **Data Preparation** - Load, reshape, and normalize image data
3. **Exploratory Data Analysis** - Visualize data distribution and sample images
4. **Model Engineering** - Design CNN architecture with multiple convolutional blocks
5. **Training & Evaluation** - Train with data augmentation and evaluate performance
6. **Model Deployment** - Save model and create prediction functions

---

## Mathematical Foundations

### 1. Convolutional Neural Networks Theory

#### 1.1 Convolution Operation

The fundamental operation in CNNs is the discrete 2D convolution, defined mathematically as:

$$S(i,j) = (I * K)(i,j) = \sum_{m}\sum_{n} I(i-m, j-n) \cdot K(m,n)$$

Where:
- $I$ is the input image/feature map
- $K$ is the kernel (filter)
- $S$ is the output feature map
- $(i,j)$ are spatial coordinates
- $(m,n)$ are kernel coordinates

**With padding and stride**, the output dimensions are:

$$O_h = \left\lfloor \frac{H + 2P - K_h}{S} \right\rfloor + 1$$

$$O_w = \left\lfloor \frac{W + 2P - K_w}{S} \right\rfloor + 1$$

Where:
- $H, W$ = input height and width
- $P$ = padding
- $K_h, K_w$ = kernel height and width
- $S$ = stride

#### 1.2 Activation Functions

**ReLU (Rectified Linear Unit)**:

$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Derivative**:

$$\frac{d}{dx}\text{ReLU}(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Softmax (Output Layer)**:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Where $K$ is the number of classes (28 in our case).

Properties:
- $0 \leq \text{softmax}(z_i) \leq 1$
- $\sum_{i=1}^{K} \text{softmax}(z_i) = 1$

#### 1.3 Pooling Operations

**Max Pooling**:

$$\text{MaxPool}(R) = \max_{(i,j) \in R} a_{i,j}$$

Where $R$ is a pooling region (typically 2×2).

**Benefits**:
- Translation invariance
- Dimensionality reduction
- Computational efficiency

---

### 2. Network Architecture

Our CNN architecture consists of multiple layers with specific mathematical transformations:

#### Layer-by-Layer Mathematical Description

**Input Layer**: $\mathbf{X} \in \mathbb{R}^{32 \times 32 \times 1}$

**Convolutional Block 1**:
1. Conv2D: $\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 * \mathbf{X} + \mathbf{b}_1)$ where $\mathbf{W}_1 \in \mathbb{R}^{3 \times 3 \times 1 \times 32}$
2. Batch Normalization: $\hat{\mathbf{h}}_1 = \text{BN}(\mathbf{h}_1)$
3. Conv2D: $\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 * \hat{\mathbf{h}}_1 + \mathbf{b}_2)$
4. MaxPooling: $\mathbf{p}_1 = \text{MaxPool}_{2\times 2}(\mathbf{h}_2)$ → Output: $16 \times 16 \times 32$
5. Dropout: $\mathbf{d}_1 = \text{Dropout}_{0.25}(\mathbf{p}_1)$

**Convolutional Block 2**:
- Similar structure with 64 filters → Output: $8 \times 8 \times 64$

**Convolutional Block 3**:
- Similar structure with 128 filters → Output: $4 \times 4 \times 128$

**Dense Layers**:

$$\mathbf{z} = \text{Flatten}(\mathbf{d}_3) \in \mathbb{R}^{2048}$$

$$\mathbf{h}_{\text{dense1}} = \text{ReLU}(\mathbf{W}_{\text{dense1}} \mathbf{z} + \mathbf{b}_{\text{dense1}})$$

$$\hat{\mathbf{y}} = \text{softmax}(\mathbf{W}_{\text{out}} \mathbf{h}_{\text{dense2}} + \mathbf{b}_{\text{out}})$$

---

### 3. Training Theory

#### 3.1 Loss Function

**Categorical Cross-Entropy**:

$$\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{i=1}^{K} y_i \log(\hat{y}_i)$$

Where:
- $\mathbf{y}$ is the one-hot encoded true label
- $\hat{\mathbf{y}}$ is the predicted probability distribution
- $K = 28$ (number of classes)

For a batch of $N$ samples:

$$\mathcal{L}_{\text{batch}} = \frac{1}{N}\sum_{n=1}^{N} \mathcal{L}(\mathbf{y}^{(n)}, \hat{\mathbf{y}}^{(n)})$$

#### 3.2 Optimization: Adam Algorithm

Adam (Adaptive Moment Estimation) updates parameters using:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

Where:
- $g_t = \nabla_\theta \mathcal{L}(\theta_t)$ (gradient)
- $\alpha = 0.001$ (learning rate)
- $\beta_1 = 0.9$ (first moment decay)
- $\beta_2 = 0.999$ (second moment decay)
- $\epsilon = 10^{-7}$ (numerical stability)

#### 3.3 Backpropagation

**Chain Rule for Gradient Computation**:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} \cdot \frac{\partial \mathbf{z}^{(l)}}{\partial \mathbf{W}^{(l)}}$$

For a convolutional layer:

$$\frac{\partial \mathcal{L}}{\partial K} = \sum_{i,j} \frac{\partial \mathcal{L}}{\partial S_{i,j}} \cdot I_{i-m,j-n}$$

---

### 4. Regularization Techniques

#### 4.1 Batch Normalization

$$\text{BN}(\mathbf{x}) = \gamma \cdot \frac{\mathbf{x} - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} + \beta$$

Where:
- $\mu_B = \frac{1}{m}\sum_{i=1}^{m} x_i$ (batch mean)
- $\sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m} (x_i - \mu_B)^2$ (batch variance)
- $\gamma, \beta$ are learnable parameters
- $\epsilon = 10^{-5}$ (stability constant)

**Benefits**:
- Reduces internal covariate shift
- Allows higher learning rates
- Acts as regularizer

#### 4.2 Dropout

During training, each neuron is kept with probability $p$:

$$\mathbf{h}_{\text{dropout}} = \begin{cases} 
\frac{\mathbf{h}}{p} & \text{with probability } p \\
0 & \text{with probability } 1-p
\end{cases}$$

We use $p = 0.75$ (dropout rate = 0.25) for convolutional layers and $p = 0.5$ for dense layers.

**Inference**: No dropout, scaling is already accounted for by division by $p$.

#### 4.3 Data Augmentation

**Affine Transformations**:

$$\mathbf{x}' = T(\mathbf{x}) = R(\theta) \cdot S(s) \cdot \mathbf{x} + \mathbf{t}$$

Where:
- $R(\theta)$ = rotation matrix (±10°)
- $S(s)$ = scaling matrix (±10%)
- $\mathbf{t}$ = translation vector (±10%)

**Augmentation increases effective dataset size**:

$$|\mathcal{D}_{\text{effective}}| \gg |\mathcal{D}_{\text{original}}|$$

---

### 5. Evaluation Metrics

#### 5.1 Accuracy

$$\text{Accuracy} = \frac{\text{TP + TN}}{\text{Total Samples}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\arg\max(\hat{y}_i) = y_i]$$

#### 5.2 Precision, Recall, F1-Score

For each class $c$:

$$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$$

$$\text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$$

$$\text{F1-Score}_c = 2 \cdot \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

**Weighted Average** (for imbalanced datasets):

$$\text{Metric}_{\text{weighted}} = \frac{1}{N}\sum_{c=1}^{K} n_c \cdot \text{Metric}_c$$

Where $n_c$ is the number of samples in class $c$.


$$\text{Top-k Accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[y_i \in \text{TopK}(\hat{\mathbf{y}}_i)]$$


#### 5.4 Confusion Matrix

$$C_{ij} = \sum_{n=1}^{N} \mathbb{1}[y^{(n)} = i \land \hat{y}^{(n)} = j]$$

Where:
- $C_{ij}$ = number of samples from class $i$ predicted as class $j$
- Diagonal elements $C_{ii}$ represent correct predictions
- Off-diagonal elements represent misclassifications

---

### 6. Learning Rate Scheduling

**ReduceLROnPlateau**:

$$\alpha_{t+1} = \begin{cases}
\alpha_t \cdot \text{factor} & \text{if no improvement for } p \text{ epochs} \\
\alpha_t & \text{otherwise}
\end{cases}$$

Parameters:
- $\text{factor} = 0.5$
- $\text{patience} = 5$ epochs
- $\alpha_{\min} = 10^{-4}$

**Benefit**: Helps escape local minima and fine-tune convergence.

---

### 7. Early Stopping

**Stopping Criterion**:

$$\text{Stop if } \min_{t' \in [t-p, t]} \mathcal{L}_{\text{val}}(t') \geq \mathcal{L}_{\text{val}}(t-p)$$

Where $p = 10$ is the patience parameter.

**Purpose**: Prevent overfitting by monitoring validation loss.

---

## Model Architecture Summary

Our CNN consists of:
- **3 Convolutional Blocks**: Each with 2 Conv2D layers, BatchNormalization, MaxPooling, and Dropout
  - Block 1: 32 filters (3×3)
  - Block 2: 64 filters (3×3)
  - Block 3: 128 filters (3×3)
- **Dense Layers**: 2 fully connected layers (512 and 256 neurons)
- **Output Layer**: Softmax activation for 28 classes
- **Total Parameters**: ~2.5M trainable parameters

---

## Model Complexity Analysis

### Parameter Count

**Convolutional Layers**:

$$\text{Params}_{\text{conv}} = (K_h \times K_w \times C_{\text{in}} + 1) \times C_{\text{out}}$$

**Dense Layers**:

$$\text{Params}_{\text{dense}} = (N_{\text{in}} + 1) \times N_{\text{out}}$$

**Total Parameters**: ~2.5M trainable parameters

### Computational Complexity

For each convolutional layer:

$$\text{FLOPs} \approx O_h \times O_w \times K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}$$

**Total FLOPs per forward pass**: ~20M operations

---
Configuration

- **Max Epochs**: 50 (with early stopping)
- **Batch Size**: 32
- **Validation Split**: 20%
- **Data Augmentation**: Rotation (±10°), shifting (±10%), zooming (±10%)
- **Optimizer**: Adam (lr=0.001)
- **Callbacks**: EarlyStopping (patience=10), ReduceLROnPlateau (patience=5)
|--------|-------|
| **Test Accuracy** | >95% |
| **Precision (weighted)** | >0.95 |
| **Recall (weighted)** | >0.95 |
| **F1-Score (weighted)** | >0.95 |
| **Top-3 Accuracy** | >0.98 |

### Training Statistics

- **Total Epochs**: ~30-40 (with early stopping)
- **Training Time**: ~15-20 minutes (GPU)
- **Batch Size**: 32
- **Final Loss**: <0.15

---

## Technical Stack

### Core Libraries

- **TensorFlow/Keras**: Deep learning framework
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualization
- **Scikit-learn**: Metrics and preprocessing



