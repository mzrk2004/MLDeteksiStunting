import joblib
import numpy as np
import pandas as pd

# Load model sekali di awal
bundle = joblib.load('models/rf_stunting_model.joblib')
model = bundle['model']
gender_map = bundle['gender_map']
inv_label_map = bundle['inv_label_map']
feature_cols = bundle['feature_cols']

# Terjemahan label ke istilah resmi Permenkes No. 2 Tahun 2020
permenkes_map = {
    'severely stunted': 'Sangat Pendek (Severely Stunted) [<-3 SD]',
    'stunted': 'Pendek (Stunted) [-3 SD s.d. <-2 SD]',
    'normal': 'Normal [-2 SD s.d. +3 SD]',
    'tinggi': 'Tinggi [>+3 SD]'
}

print("=== SIMULASI PREDIKSI STUNTING BALITA ===")
print("Ketik 'exit' pada input umur untuk keluar.\n")

while True:
    umur_str = input("Umur anak (0-60 bulan)           : ").strip()
    if umur_str.lower() == 'exit':
        break

    jk = input("Jenis kelamin (laki-laki/perempuan): ").strip().lower()
    tb_str = input("Tinggi/Panjang badan (cm)        : ").strip()

    # Validasi input dasar
    try:
        umur = int(umur_str)
        tb = float(tb_str)
        if not (0 <= umur <= 60):
            print("-> Error: Umur harus di rentang 0 sampai 60 bulan.\n")
            continue
        if jk not in gender_map:
            print("-> Error: Jenis kelamin harus 'laki-laki' atau 'perempuan'.\n")
            continue
        if not (35 <= tb <= 140):
            print("-> Error: Tinggi badan di luar batas wajar balita (35-140 cm).\n")
            continue
    except ValueError:
        print("-> Error: Umur dan Tinggi Badan harus berupa angka.\n")
        continue

    # Prediksi
    data_input = pd.DataFrame([[umur, gender_map[jk], tb]], columns=feature_cols)
    pred_idx = model.predict(data_input)[0]
    proba = model.predict_proba(data_input)[0]

    label_raw = inv_label_map[pred_idx]
    confidence = float(np.max(proba)) * 100

    print("\n--- HASIL DETEKSI ---")
    print(f"Status Gizi : {permenkes_map[label_raw]}")
    print(f"Keyakinan   : {confidence:.2f}%")
    print("Rincian Probabilitas:")
    for i, p in enumerate(proba):
        print(f"  - {inv_label_map[i]:17s}: {p*100:.2f}%")

    # Peringatan batas ambang (borderline)
    if confidence < 80.0:
        print("PERINGATAN  : Nilai berada di dekat garis batas SD. Mohon ukur ulang tinggi badan anak.")
    print("-" * 40 + "\n")