# Klasifikasi Status Stunting Balita (Machine Learning)

Model *Machine Learning* berbasis **Supervised Learning — Multiclass Classification (4 Kelas)** menggunakan algoritma **Random Forest** untuk mengklasifikasikan status gizi (stunting) balita usia 0–60 bulan berdasarkan indeks Tinggi Badan menurut Umur (PB/U & TB/U) mengacu pada **Permenkes No. 2 Tahun 2020**.

Model ini dirancang untuk diintegrasikan ke dalam aplikasi web posyandu guna membantu kader melakukan skrining dini status stunting anak.

---

## Kategori Status Gizi (Target)

| Kode | Label Dataset | Kategori Permenkes No. 2 Tahun 2020 | Ambang Batas Z-Score (PB/U atau TB/U) |
| :---: | :--- | :--- | :--- |
| `0` | `severely stunted` | Sangat Pendek (*Severely Stunted*) | `< -3 SD` |
| `1` | `stunted` | Pendek (*Stunted*) | `-3 SD s.d. < -2 SD` |
| `2` | `normal` | Normal | `-2 SD s.d. +3 SD` |
| `3` | `tinggi` | Tinggi | `> +3 SD` |

---

## Struktur Proyek

```text
ml-stunting/
├── data/
│   └── data_balita.csv               # Dataset mentah balita (0–60 bulan)
├── models/
│   ├── rf_stunting_model.joblib      # Model final + metadata mapping siap pakai
│   └── feature_importance.png        # Grafik kontribusi fitur
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis (EDA)
│   └── 02_modeling.ipynb             # Preprocessing, komparasi model, tuning, & evaluasi
├── .gitignore                        # Pengecualian file environment & cache
├── README.md                         # Dokumentasi proyek
├── requirements.txt                  # Daftar dependensi Python
└── test_model.py                     # Skrip pengujian interaktif via terminal (simulasi kader)
```

---

## Ringkasan Dataset & Preprocessing

* **Dataset:** [Dataset Stunting](https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows)
* **Ukuran awal:** 120.999 baris × 4 kolom (`0` *missing values*).
* **Pembersihan duplikat:** Ditemukan 81.574 baris duplikat identik (67,42%) yang dihapus sebelum *split data* untuk mencegah *data leakage*, menyisakan **39.425 baris unik**.
* **Fitur input (3 fitur):** `Umur (bulan)` (0–60), `Jenis Kelamin` (`laki-laki` = 0, `perempuan` = 1), dan `Tinggi Badan (cm)` (40,01–128,00 cm).
* **Pembagian data (*Stratified Split* 80:20):**
  * *Training Set*: **31.540 baris**
  * *Testing Set*: **7.885 baris**
* **Distribusi kelas pada data unik:** `normal` (54,57%), `tinggi` (17,69%), `severely stunted` (16,54%), dan `stunted` (11,20%).

---

## Cara Instalasi & Penggunaan

### 1. Clone Repository
```bash
git clone [https://github.com/mzrk2004/ml-stunting.git](https://github.com/mzrk2004/ml-stunting.git)
cd ml-stunting
```

### 2. Buat & Aktifkan Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Menjalankan Ulang Eksperimen (EDA & Training)
1. Buka folder proyek di VS Code atau Jupyter Notebook.
2. Pilih interpreter/kernel Python dari `.venv`.
3. Jalankan `notebooks/01_eda.ipynb` untuk eksplorasi dan visualisasi data.
4. Jalankan `notebooks/02_modeling.ipynb` secara berurutan untuk melatih ulang model, melakukan *hyperparameter tuning*, mengevaluasi performa, dan menyimpan ulang file `models/rf_stunting_model.joblib`.

---

## Cara Tes Model

### 1. Uji Interaktif via Terminal (Simulasi Kader Posyandu)
Pastikan virtual environment `.venv` sudah aktif, lalu jalankan:
```bash
python test_model.py
```
Masukkan parameter yang diminta secara bertahap:
* **Umur anak:** rentang `0` hingga `60` bulan
* **Jenis kelamin:** `laki-laki` atau `perempuan`
* **Tinggi/Panjang badan:** angka dalam satuan cm (rentang wajar `35`–`140` cm)

Contoh keluaran program:
```text
--- HASIL DETEKSI ---
Status Gizi : Tinggi [>+3 SD]
Keyakinan   : 99.00%
Rincian Probabilitas:
  - severely stunted : 0.00%
  - stunted          : 0.00%
  - normal           : 1.00%
  - tinggi           : 99.00%
```
Ketik `exit` pada input umur untuk keluar dari program.

### 2. Penggunaan Model di Kode Python / Backend API
File `models/rf_stunting_model.joblib` sudah membungkus model beserta kamus *encoding* (`gender_map`, `inv_label_map`, `feature_cols`):

```python
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load('models/rf_stunting_model.joblib')

def predict_stunting(umur_bulan: int, jenis_kelamin: str, tinggi_badan_cm: float) -> dict:
    jk_enc = bundle['gender_map'][jenis_kelamin.lower().strip()]
    X_in = pd.DataFrame([[umur_bulan, jk_enc, tinggi_badan_cm]], columns=bundle['feature_cols'])
    
    pred_idx = bundle['model'].predict(X_in)[0]
    proba = bundle['model'].predict_proba(X_in)[0]
    confidence = round(float(np.max(proba)) * 100, 2)
    
    return {
        'status_gizi': bundle['inv_label_map'][pred_idx],
        'confidence': confidence,
        'perlu_ukur_ulang': confidence < 85.0
    }
```

---

## Hasil Evaluasi Model

### Performa Model Final (Random Forest Tuned — Test Set)
* **Hyperparameter terbaik:** `n_estimators=200`, `max_depth=30`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight=None`
* **Test Accuracy:** `99,14%`
* **Test Macro F1-Score:** `98,80%`

| Kelas Status Gizi | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `severely stunted` | 0,9893 | 0,9916 | 0,9904 | 1.304 |
| `stunted` | 0,9708 | 0,9796 | 0,9752 | 883 |
| `normal` | 0,9958 | 0,9942 | 0,9950 | 4.303 |
| `tinggi` | 0,9928 | 0,9900 | 0,9914 | 1.395 |
| **Macro Average** | **0,9872** | **0,9888** | **0,9880** | **7.885** |

### Feature Importance
Kontribusi masing-masing fitur terhadap keputusan model Random Forest:
* **Tinggi Badan (cm):** `60,87%`
* **Umur (bulan):** `38,91%`
* **Jenis Kelamin:** `0,21%` *(tetap esensial untuk menentukan pergeseran batas kurva pertumbuhan antara anak laki-laki dan perempuan)*

---

## Hasil Error Analysis

Pengujian mendalam terhadap 7.885 data uji menunjukkan hasil berikut:

* **Total kesalahan prediksi:** **68 kasus** dari 7.885 data uji (**0,86%** *error rate*).
* **Kalibrasi keyakinan (*Confidence*):**
  * Rata-rata *confidence* saat prediksi **BENAR**: **`98,11%`**
  * Rata-rata *confidence* saat prediksi **SALAH**: **`65,49%`**

### Distribusi Pola Kesalahan

| Label Aktual | Prediksi Model | Jumlah Kasus |
| :--- | :--- | :---: |
| `normal` | `stunted` | 15 |
| `tinggi` | `normal` | 14 |
| `stunted` | `severely stunted` | 14 |
| `severely stunted` | `stunted` | 11 |
| `normal` | `tinggi` | 10 |
| `stunted` | `normal` | 4 |
| **Total** | | **68** |

### Temuan Utama & Mitigasi Produksi
1. **Nol kesalahan fatal lintas kelas:** Seluruh kesalahan hanya terjadi pada dua kategori yang bersebelahan tepat di garis perbatasan SD. Model tidak pernah salah memprediksi anak `severely stunted` sebagai `normal` maupun sebaliknya.
2. **Sangat minim *False Negative*:** Risiko paling kritis pada skrining kesehatan (`stunted` terdeteksi `normal`) merupakan kesalahan paling sedikit, yaitu hanya **4 dari 7.885 kasus (0,05%)**. Model cenderung bersikap lebih waspada saat menghadapi kasus perbatasan.
3. **Ambang peringatan otomatis (*Guardrail*):** Karena *confidence* turun tajam pada kasus perbatasan (beberapa kesalahan berada di rentang 51%–83,5%), sistem direkomendasikan menampilkan peringatan **"Ukur Ulang Tinggi Badan"** apabila skor keyakinan model berada di bawah **`85%`**.