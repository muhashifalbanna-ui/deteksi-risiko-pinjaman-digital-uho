import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from cf_engine import ForwardChainingCF
from train_model import train_and_evaluate

st.set_page_config(
    page_title="Deteksi Risiko Gagal Bayar Pinjaman Digital - Mahasiswa UHO",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    if not os.path.exists("model_artifacts.joblib"):
        return train_and_evaluate()
    return joblib.load("model_artifacts.joblib")


st.title("Sistem Cerdas Deteksi Risiko Gagal Bayar Pinjaman Digital")
st.caption(
    "Konteks Mahasiswa Universitas Halu Oleo (UHO) | Komparasi XGBoost, SVM, dan Forward Chaining–Certainty Factor"
)

with st.spinner("Memuat model machine learning dan basis aturan..."):
    artifacts = load_artifacts()

if "custom_cf" not in st.session_state:
    st.session_state.custom_cf = {}

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Simulasi Deteksi Risiko",
        "2. Komparasi XGBoost vs SVM",
        "3. Basis Aturan & Certainty Factor",
        "4. Analisis Masalah, Etika & SDGs",
    ]
)

with tab1:
    st.subheader("Simulasi Profil Finansial Mahasiswa UHO")
    preset = st.selectbox(
        "Pilih Skenario Uji Cepat (Preset Demo) atau Atur Manual:",
        [
            "Custom (Input Manual)",
            "Skenario A: Mahasiswa Risiko Rendah (Uang Saku Cukup, Tanpa Riwayat Macet)",
            "Skenario B: Mahasiswa Risiko Tinggi (Kos, Cicilan > 35%, Belum Kerja)",
            "Skenario C: Mahasiswa Risiko Sangat Tinggi (Riwayat Macet, Bunga Tinggi, Konsumtif)",
        ],
    )

    defaults = {
        "age": 20,
        "monthly_income_rp": 2000000,
        "loan_amnt_rp": 3000000,
        "emp_length": 0.0,
        "home": "RENT",
        "intent": "EDUCATION",
        "grade": "B",
        "int_rate": 11.5,
        "default_hist": "N",
        "cred_hist": 2,
    }

    if preset.startswith("Skenario A"):
        defaults.update(
            {
                "age": 21,
                "monthly_income_rp": 3500000,
                "loan_amnt_rp": 2500000,
                "emp_length": 2.0,
                "home": "OWN",
                "intent": "EDUCATION",
                "grade": "A",
                "int_rate": 7.5,
                "default_hist": "N",
                "cred_hist": 3,
            }
        )
    elif preset.startswith("Skenario B"):
        defaults.update(
            {
                "age": 20,
                "monthly_income_rp": 1500000,
                "loan_amnt_rp": 6500000,
                "emp_length": 0.0,
                "home": "RENT",
                "intent": "PERSONAL",
                "grade": "C",
                "int_rate": 14.5,
                "default_hist": "N",
                "cred_hist": 2,
            }
        )
    elif preset.startswith("Skenario C"):
        defaults.update(
            {
                "age": 19,
                "monthly_income_rp": 1200000,
                "loan_amnt_rp": 6000000,
                "emp_length": 0.0,
                "home": "RENT",
                "intent": "DEBTCONSOLIDATION",
                "grade": "E",
                "int_rate": 17.5,
                "default_hist": "Y",
                "cred_hist": 2,
            }
        )

    col_form, col_result = st.columns([1.15, 1])

    with col_form:
        with st.form("form_prediksi"):
            selected_model = st.radio(
                "Pilih Model Machine Learning Pembanding:",
                ["XGBoost", "SVM"],
                horizontal=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                person_age = st.number_input("Usia Mahasiswa (Tahun)", 17, 65, defaults["age"])
                monthly_income_rp = st.number_input(
                    "Uang Saku / Pemasukan per Bulan (Rp)",
                    min_value=500000,
                    max_value=50000000,
                    value=defaults["monthly_income_rp"],
                    step=100000,
                )
                loan_amnt_rp = st.number_input(
                    "Nominal Pinjaman Digital (Rp)",
                    min_value=500000,
                    max_value=35000000,
                    value=defaults["loan_amnt_rp"],
                    step=250000,
                )
                person_emp_length = st.number_input(
                    "Lama Kerja Paruh Waktu / Magang (Tahun)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(defaults["emp_length"]),
                    step=0.5,
                )
                person_home_ownership = st.selectbox(
                    "Status Tempat Tinggal",
                    ["RENT", "OWN", "MORTGAGE", "OTHER"],
                    index=["RENT", "OWN", "MORTGAGE", "OTHER"].index(defaults["home"]),
                    format_func=lambda x: {
                        "RENT": "RENT (Kos / Kontrak)",
                        "OWN": "OWN (Milik Keluarga / Sendiri)",
                        "MORTGAGE": "MORTGAGE (Cicilan Rumah)",
                        "OTHER": "OTHER (Asrama / Lainnya)",
                    }[x],
                )

            with c2:
                loan_intent = st.selectbox(
                    "Tujuan Pinjaman",
                    [
                        "EDUCATION",
                        "MEDICAL",
                        "VENTURE",
                        "PERSONAL",
                        "DEBTCONSOLIDATION",
                        "HOMEIMPROVEMENT",
                    ],
                    index=[
                        "EDUCATION",
                        "MEDICAL",
                        "VENTURE",
                        "PERSONAL",
                        "DEBTCONSOLIDATION",
                        "HOMEIMPROVEMENT",
                    ].index(defaults["intent"]),
                    format_func=lambda x: {
                        "EDUCATION": "EDUCATION (UKT / Buku / Tugas Akhir)",
                        "MEDICAL": "MEDICAL (Kesehatan / Darurat Medis)",
                        "VENTURE": "VENTURE (Modal Usaha Mahasiswa)",
                        "PERSONAL": "PERSONAL (Kebutuhan Pribadi / Gaya Hidup)",
                        "DEBTCONSOLIDATION": "DEBTCONSOLIDATION (Tutup Pinjaman Lain)",
                        "HOMEIMPROVEMENT": "HOMEIMPROVEMENT (Perbaikan Fasilitas)",
                    }[x],
                )
                loan_grade = st.selectbox(
                    "Grade Risiko Pinjaman",
                    ["A", "B", "C", "D", "E", "F", "G"],
                    index=["A", "B", "C", "D", "E", "F", "G"].index(defaults["grade"]),
                )
                loan_int_rate = st.slider(
                    "Suku Bunga Pinjaman per Tahun (%)",
                    min_value=5.0,
                    max_value=25.0,
                    value=float(defaults["int_rate"]),
                    step=0.1,
                )
                cb_person_default_on_file = st.selectbox(
                    "Riwayat Gagal Bayar / Galbay Sebelumnya",
                    ["N", "Y"],
                    index=["N", "Y"].index(defaults["default_hist"]),
                    format_func=lambda x: "N (Tidak Pernah)" if x == "N" else "Y (Pernah Gagal Bayar)",
                )
                cb_person_cred_hist_length = st.number_input(
                    "Lama Riwayat Akun Kredit / Paylater (Tahun)",
                    min_value=1,
                    max_value=25,
                    value=defaults["cred_hist"],
                )

            st.form_submit_button("Analisis Risiko Sekarang", use_container_width=True)

    annual_income_rp = monthly_income_rp * 12
    normalized_income = annual_income_rp / 1000.0
    normalized_loan = loan_amnt_rp / 1000.0
    loan_percent_income = round(loan_amnt_rp / annual_income_rp, 4)

    input_df = pd.DataFrame(
        [
            {
                "person_age": person_age,
                "person_income": normalized_income,
                "person_emp_length": person_emp_length,
                "loan_amnt": normalized_loan,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
                "person_home_ownership": person_home_ownership,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "cb_person_default_on_file": cb_person_default_on_file,
            }
        ]
    )

    model = artifacts["xgb_model"] if selected_model == "XGBoost" else artifacts["svm_model"]
    ml_prob = float(model.predict_proba(input_df)[0][1])
    ml_pred = int(model.predict(input_df)[0])

    cf_engine = ForwardChainingCF(custom_cf=st.session_state.custom_cf)
    cf_output = cf_engine.infer(input_df.iloc[0].to_dict(), ml_prob=ml_prob)

    with col_result:
        st.markdown("#### Hasil Evaluasi Hybrid (ML + Forward Chaining CF)")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            f"Probabilitas {selected_model}",
            f"{ml_prob * 100:.2f}%",
            "Berisiko (1)" if ml_pred == 1 else "Lancar (0)",
        )
        m2.metric(
            "Certainty Factor (CF)",
            f"{cf_output['final_risk_cf'] * 100:.2f}%",
            cf_output["risk_level"],
        )
        m3.metric(
            "Rasio Pinjaman/Tahun",
            f"{loan_percent_income * 100:.1f}%",
            "Batas Aman <= 30%",
        )

        level = cf_output["risk_level"]
        if level in ["SANGAT TINGGI", "TINGGI"]:
            st.error(f"**Status Risiko: {level}** — {cf_output['recommendation']}")
        elif level == "SEDANG":
            st.warning(f"**Status Risiko: {level}** — {cf_output['recommendation']}")
        else:
            st.success(f"**Status Risiko: {level}** — {cf_output['recommendation']}")

        st.markdown("#### Jejak Inferensi Forward Chaining (Aturan Aktif)")
        if cf_output["fired_rules"]:
            trace_df = pd.DataFrame(cf_output["fired_rules"])
            st.dataframe(trace_df, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada aturan risiko yang terpicu untuk profil ini.")

with tab2:
    st.subheader("Evaluasi & Komparasi Model Machine Learning (Split 80:20)")
    info = artifacts["dataset_info"]
    st.write(
        f"Total Dataset Bersih: **{info['total_rows']:,} baris** | "
        f"Data Latih (80%): **{info['train_rows']:,} baris** | "
        f"Data Uji (20%): **{info['test_rows']:,} baris**"
    )

    c_cv, c_test = st.columns(2)
    with c_cv:
        st.markdown("#### 1. Validasi Silang (5-Fold Stratified CV)")
        cv_df = pd.DataFrame(artifacts["cv_summary"]).T
        cv_df.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        st.dataframe(cv_df.style.format("{:.4f}"), use_container_width=True)

    with c_test:
        st.markdown("#### 2. Evaluasi Data Uji (20% Test Set)")
        test_clean = {
            m: {k: v for k, v in vals.items() if k != "confusion_matrix"}
            for m, vals in artifacts["test_summary"].items()
        }
        test_df_res = pd.DataFrame(test_clean).T
        test_df_res.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        st.dataframe(test_df_res.style.format("{:.4f}"), use_container_width=True)

    st.markdown("#### 3. Perbandingan Confusion Matrix & Grafik Metrik")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for idx, model_name in enumerate(["XGBoost", "SVM"]):
        cm = np.array(artifacts["test_summary"][model_name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues" if idx == 0 else "Purples",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Pred: Lancar (0)", "Pred: Gagal (1)"],
            yticklabels=["Aktual: Lancar (0)", "Aktual: Gagal (1)"],
        )
        axes[idx].set_title(f"Confusion Matrix - {model_name}")

    test_df_res.T.plot(kind="bar", ax=axes[2], color=["#1f77b4", "#7b2cbf"], rot=25)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("Perbandingan Metrik Data Uji (20%)")
    axes[2].legend(loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)

with tab3:
    st.subheader("Basis Pengetahuan 10 Aturan IF-THEN & Editor Parameter CF")
    st.write(
        "Ubah bobot Certainty Factor Pakar di bawah ini untuk menguji perubahan penalaran sistem secara langsung pada Tab 1."
    )

    base_engine = ForwardChainingCF(custom_cf=st.session_state.custom_cf)
    rules_table = pd.DataFrame(
        [
            {
                "Kode": r["id"],
                "Nama Aturan": r["name"],
                "Premis (IF)": r["condition_text"],
                "Konklusi (THEN)": r["consequent"],
                "CF Pakar Aktif": r["cf_expert"],
            }
            for r in base_engine.rules
        ]
    )
    st.dataframe(rules_table, use_container_width=True, hide_index=True)

    st.markdown("#### Ubah Nilai CF Pakar (Simulasi Tanya Jawab / Demo)")
    cols_slider = st.columns(2)
    for idx, rule in enumerate(base_engine.rules):
        with cols_slider[idx % 2]:
            new_val = st.slider(
                f"{rule['id']} - {rule['name']}",
                min_value=0.10,
                max_value=1.00,
                value=float(rule["cf_expert"]),
                step=0.05,
                key=f"slider_{rule['id']}",
            )
            st.session_state.custom_cf[rule["id"]] = new_val

    if st.button("Reset Semua CF ke Nilai Default"):
        st.session_state.custom_cf = {}
        st.rerun()

with tab4:
    st.subheader("Analisis Masalah, Etika AI (UU PDP), dan Keberlanjutan (SDGs)")
    st.markdown(
        """
        **1. Analisis Masalah Konteks Mahasiswa Universitas Halu Oleo (UHO)**
        * **Permasalahan Nyata:** Kemudahan akses pinjaman digital (*paylater* dan pinjol) berisiko menjerat mahasiswa yang belum memiliki penghasilan tetap, khususnya mahasiswa perantau di Kendari yang menanggung biaya kos dan kebutuhan kuliah.
        * **Pengguna Sistem:** Mahasiswa UHO (simulasi mandiri sebelum mengambil pinjaman), Dosen Penasihat Akademik (PA), dan Unit Konseling Kemahasiswaan.
        * **Adaptasi & Normalisasi Fitur:** Pemasukan bulanan mahasiswa dan nominal pinjaman dalam Rupiah disetahunkan dan dinormalisasi dengan faktor skala `1.000` agar selaras dengan distribusi pelatihan dataset (`credit_risk_dataset`), sementara rasio pinjaman terhadap pendapatan (`loan_percent_income`) bersifat invarian terhadap satuan mata uang.

        **2. Etika AI, Privasi Data, dan Mitigasi Risiko**
        * **Perlindungan Data Pribadi (UU No. 27 Tahun 2022):** Sistem menerapkan prinsip *privacy-by-design* tanpa mengumpulkan atau menyimpan NIM, nama lengkap, nomor KTP, maupun kontak pribadi mahasiswa.
        * **Analisis Bias & Keadilan:** Karena dataset sumber berasal dari riwayat kredit publik non-lokal, sistem menghindari keputusan otomatis (*automated rejection*) dan menempatkan manusia sebagai pengendali (*human-in-the-loop*) melalui rekomendasi edukatif dan konsultasi Dosen PA.
        * **Mitigasi Salah Prediksi:** Penggunaan `scale_pos_weight` pada XGBoost dan `class_weight='balanced'` pada SVM meminimalkan *False Negative* (mahasiswa berisiko tinggi yang lolos tanpa peringatan), sedangkan lapisan *Forward Chaining–Certainty Factor* memberikan transparansi alasan di balik setiap skor risiko.

        **3. Keterkaitan Tujuan Pembangunan Berkelanjutan (SDGs)**
        * **SDG 1 (Tanpa Kemiskinan):** Melindungi mahasiswa dari kerentanan finansial dan jerat bunga pinjaman digital yang eksploitatif.
        * **SDG 4 (Pendidikan Berkualitas):** Mencegah risiko putus kuliah (*drop out*) akibat tekanan utang konsumtif.
        * **SDG 8 (Pekerjaan Layak dan Pertumbuhan Ekonomi):** Mendorong literasi keuangan dan pengelolaan arus kas yang sehat sejak masa studi.
        """
    )
