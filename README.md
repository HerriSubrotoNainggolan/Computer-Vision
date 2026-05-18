# Image Classification EMNIST Letters — HOG + SVM

Midterm Project — Computer Vision RE604  
**Herri Subroto Nainggolan**

---

## Tentang Project

Project ini mengklasifikasi huruf tulisan tangan (A–Z) dari dataset EMNIST Letters menggunakan pipeline klasifikasi tradisional berbasis **HOG Feature Extraction** dan **Support Vector Machine (SVM)**. Parameter SVM dicari secara otomatis menggunakan **Grid Search** dengan 5-fold Cross Validation.

---

## Dataset

**EMNIST Letters** — Extended MNIST untuk huruf tulisan tangan

- Sumber: [Kaggle EMNIST Dataset](https://www.kaggle.com/datasets/crawford/emnist/data)
- Format: CSV (kolom 0 = label, kolom 1–784 = nilai piksel gambar 28×28)
- Kelas: 26 kelas (huruf A–Z)
- Sampel yang digunakan: **2600 sampel** (100 per kelas, balanced)

---

## Pipeline

```
Dataset EMNIST
      │
      ▼
Load & Shuffle CSV
      │
      ▼
Balanced Sampling (100 sampel/kelas → 2600 total)
      │
      ▼
HOG Feature Extraction (784 piksel → 1728 fitur)
      │
      ▼
Train/Test Split 80/20 + StandardScaler
      │
      ▼
SVM + Grid Search (5-Fold CV)
      │
      ▼
Evaluasi (Accuracy, Precision, Recall, F1-Score)
```

---

## Struktur File

```
📁 project/
├── Computer_Vision.ipynb       # notebook utama
├── emnist-letters-train.csv    # dataset (download dari Kaggle)
├── samples.png                 # visualisasi sampel dataset
├── hog_viz.png                 # visualisasi HOG feature
├── gridsearch.png              # hasil grid search
├── confusion_matrix.png        # confusion matrix
├── train_test.png              # perbandingan train vs test
├── f1_per_class.png            # F1-score per kelas
└── README.md
```

---

## Cara Menjalankan

**1. Clone repository**
```bash
git clone https://github.com/username/repo-name.git
cd repo-name
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scikit-image
```

**3. Download dataset**

Download file `emnist-letters-train.csv` dari [Kaggle](https://www.kaggle.com/datasets/crawford/emnist/data) dan taruh satu folder dengan notebook.

**4. Jalankan notebook**
```bash
jupyter notebook Computer_Vision.ipynb
```

Jalankan semua sel dari atas ke bawah (Run All).

---

## Metode

### HOG Feature Extraction

HOG (Histogram of Oriented Gradients) mengekstrak informasi arah tepi dan garis dari gambar, yang lebih representatif dibanding raw piksel untuk mengenali bentuk huruf.

| Parameter | Nilai | Keterangan |
|-----------|-------|------------|
| `orientations` | 12 | Jumlah arah gradien (default 8) |
| `pixels_per_cell` | (4, 4) | Ukuran sel (default 8×8) |
| `cells_per_block` | (2, 2) | Ukuran blok normalisasi |
| `block_norm` | L2-Hys | Metode normalisasi |
| `transform_sqrt` | True | Gamma correction |

Dimensi fitur: **784 piksel → 1728 fitur HOG**

### SVM + Grid Search

Parameter yang dicari menggunakan Grid Search:

| Parameter | Nilai yang Diuji |
|-----------|-----------------|
| `C` | 0.1, 1, 10 |
| `kernel` | rbf, poly |
| `gamma` | scale, auto |

Total kombinasi: **12 kombinasi × 5-fold CV = 60 percobaan**

**Parameter terbaik yang ditemukan:**
```
C = 10 | kernel = rbf | gamma = scale
CV Accuracy = 80.77%
```

---

## Hasil

| Metrik | Training | Testing |
|--------|----------|---------|
| Accuracy | - | - |
| Precision | - | - |
| Recall | - | - |
| F1-Score | - | - |

> Isi tabel di atas dengan hasil aktual setelah menjalankan notebook.

---

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
scikit-image
jupyter
```

---

## Referensi

- [EMNIST Dataset — Cohen et al.](https://arxiv.org/abs/1702.05373)
- [HOG — Dalal & Triggs, 2005](https://ieeexplore.ieee.org/document/1467360)
- [Scikit-learn SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- [Scikit-image HOG Documentation](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog)
