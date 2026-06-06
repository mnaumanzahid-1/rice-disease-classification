# AI-Based Rice Disease Classification System

A deep learning project that classifies rice leaf diseases from images using a Convolutional Neural Network (CNN). Trained on 10,407 labelled images across 10 disease classes, achieving **98.77% training accuracy** and **85.43% validation accuracy**.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![CNN](https://img.shields.io/badge/Model-CNN-8E44AD)
![Colab](https://img.shields.io/badge/Trained%20on-Google%20Colab%20T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

---

## Results

| Metric | Value |
|--------|-------|
| Training Accuracy (Epoch 39) | **98.77%** |
| Validation Accuracy (Epoch 39) | **85.43%** |
| Training Loss | 0.0421 |
| Validation Loss | 0.9237 |
| Dataset Size | 10,407 images |
| Classes | 10 disease categories |
| Epochs Run | 39 / 50 |

---

## Disease Classes

| # | Class | Images |
|---|-------|--------|
| 1 | normal (healthy) | 1,764 |
| 2 | blast | 1,738 |
| 3 | hispa | 1,594 |
| 4 | dead_heart | 1,442 |
| 5 | tungro | 1,088 |
| 6 | brown_spot | 965 |
| 7 | downy_mildew | 620 |
| 8 | bacterial_leaf_blight | 479 |
| 9 | bacterial_leaf_streak | 380 |
| 10 | bacterial_panicle_blight | 337 |

---

## Model Architecture

Custom Sequential CNN with 4 convolutional blocks:

```
Input (224×224×3)
→ Rescaling (1./255)
→ Conv2D(128, 3×3, ReLU) → MaxPooling2D
→ Conv2D(64,  3×3, ReLU) → MaxPooling2D
→ Conv2D(32,  3×3, ReLU) → MaxPooling2D
→ Conv2D(16,  3×3, ReLU) → MaxPooling2D
→ Flatten
→ Dropout(0.25)
→ Dense(128, ReLU)
→ Dense(10, Softmax)
```

**Total parameters:** ~1.2M  
**Optimiser:** Adam  
**Loss:** SparseCategoricalCrossentropy  
**Regularisation:** Dropout(0.25) + EarlyStopping(patience=30)

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| TensorFlow / Keras | CNN model, training, data pipeline |
| pandas | CSV label loading and inspection |
| numpy | Array operations |
| matplotlib | Accuracy/loss curves, sample image grids |
| seaborn | Distribution plots |
| scikit-learn | LabelEncoder for class labels |

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Upload `Rice_Disease_classification.ipynb` to Google Colab
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Upload the dataset to Google Drive and mount it:
```python
from google.colab import drive
drive.mount('/content/drive')
```
4. Update the dataset path in the notebook to point to your Drive folder
5. Run all cells

### Option 2 — Local
```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Rice_Disease_classification.ipynb
```

> **Note:** CPU training takes ~1h 52min per epoch. GPU is strongly recommended.

---

## Dataset

The dataset is not included in this repo due to size (~1GB). It contains:
- 10,407 rice leaf images in 10 subfolders (one per disease class)
- `train.csv` with columns: image_id, label, variety, age

---

## Training Progress

Accuracy climbed from **28%** at epoch 1 to **98.77%** by epoch 39:

| Epoch | Train Acc | Val Acc |
|-------|-----------|---------|
| 1 | 28.21% | 37.33% |
| 5 | 82.05% | 77.53% |
| 10 | 93.21% | 80.49% |
| 20 | 97.11% | 83.62% |
| 30 | 97.74% | 85.05% |
| 39 | 98.77% | 85.43% |

---

## Author

**Muhammad Nauman Zahid**  
BS Software Engineering — IMSciences, Peshawar  
[LinkedIn](https://www.linkedin.com/in/muhammad-nauman-zahid/) · [GitHub](https://github.com/mnaumanzahid-1)
