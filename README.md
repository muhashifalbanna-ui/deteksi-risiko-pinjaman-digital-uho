# Sistem Cerdas Deteksi Risiko Gagal Bayar Pinjaman Digital dalam Konteks Mahasiswa UHO

Proyek Final Mata Kuliah Kecerdasan Buatan (EEA63032) - Universitas Halu Oleo.
Mengintegrasikan komparasi algoritma **XGBoost** dan **Support Vector Machine (SVM)** dengan mesin inferensi **Forward Chaining & Certainty Factor (10 Aturan IF-THEN)**.

## Struktur File
- `app.py`: Antarmuka web interaktif berbasis Streamlit.
- `train_model.py`: Skrip pelatihan dan evaluasi model (5-Fold Stratified CV dan Split 80:20).
- `cf_engine.py`: Modul mesin inferensi Forward Chaining & Certainty Factor.
- `credit_risk_train_80.csv`: Dataset latih bersih (80% / 25.927 baris).
- `credit_risk_test_20.csv`: Dataset uji bersih (20% / 6.482 baris).
- `requirements.txt`: Daftar dependensi Python.

## Cara Menjalankan Lokal di VS Code
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
