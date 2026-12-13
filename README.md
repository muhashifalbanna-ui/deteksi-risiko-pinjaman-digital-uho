# Sistem Cerdas Deteksi Risiko Gagal Bayar Pinjaman Digital dalam Konteks Mahasiswa UHO

Proyek Final Mata Kuliah Kecerdasan Buatan (EEA63032) — Jurusan Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo (UHO).
Mengintegrasikan komparasi algoritma **XGBoost** dan **Support Vector Machine (SVM Kernel RBF)** dengan mesin inferensi **Forward Chaining & Certainty Factor (10 Aturan IF-THEN)**.

## Tautan Demo Aplikasi (Streamlit Cloud)
- **Live App:** [https://deteksi-risiko-pinjaman-digital-uho.streamlit.app/](https://deteksi-risiko-pinjaman-digital-uho.streamlit.app/)

## Struktur Repositori
- `app.py`: Antarmuka web interaktif berbasis Streamlit (4 tab: Simulasi, Komparasi Model, Editor Aturan CF, Etika & SDGs).
- `train_model.py`: Skrip pelatihan dan evaluasi model (5-Fold Stratified CV dan Split 80:20).
- `cf_engine.py`: Modul mesin inferensi Forward Chaining & Certainty Factor.
- `plot_confusion_matrix.py`: Skrip generator grafik perbandingan Confusion Matrix resolusi 300 DPI.
- `credit_risk_train_80.csv` & `credit_risk_test_20.csv`: Dataset bersih hasil pembagian stratifikasi 80:20 (32.409 baris).
- `requirements.txt`: Daftar dependensi Python.

## Visualisasi Hasil Confusion Matrix (Data Uji 20%)
![Hasil Confusion Matrix](hasil_confusion_matrix.png)

## Pernyataan Penggunaan AI
- **Alat yang Digunakan:** Gemini AI.
- **Bagian yang Dibantu:** Pembersihan dan pembagian stratifikasi dataset 80:20, penyusunan kerangka modul `train_model.py`, `cf_engine.py`, `app.py`, serta pembuatan skrip visualisasi `plot_confusion_matrix.py`.
- **Cara Memeriksa Hasil:** Seluruh kode diuji secara lokal melalui terminal VS Code (`python train_model.py` dan `streamlit run app.py`), diverifikasi metrik evaluasinya menggunakan 5-Fold Stratified Cross-Validation serta pengujian langsung pada 3 skenario profil mahasiswa.
