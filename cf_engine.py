class ForwardChainingCF:
    def __init__(self, custom_cf=None):
        self.rules = [
            {
                "id": "R1",
                "name": "Prediksi ML Berisiko Gagal Bayar",
                "condition_text": "Probabilitas ML >= 0.50",
                "antecedents": ["ml_high_risk"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.85,
                "is_target": True
            },
            {
                "id": "R2",
                "name": "Tekanan Likuiditas Mahasiswa",
                "condition_text": "Rasio Cicilan > 30% DAN Lama Kerja < 1 Tahun",
                "antecedents": ["rasio_cicilan_tinggi", "kerja_singkat"],
                "consequent": "tekanan_likuiditas",
                "cf_expert": 0.80,
                "is_target": False
            },
            {
                "id": "R3",
                "name": "Kerentanan Mahasiswa Kos Tertekan Likuiditas",
                "condition_text": "Tekanan Likuiditas (R2) DAN Status Tinggal Kos/Kontrak",
                "antecedents": ["tekanan_likuiditas", "status_kos"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.78,
                "is_target": True
            },
            {
                "id": "R4",
                "name": "Riwayat Gagal Bayar & Grade Buruk",
                "condition_text": "Pernah Gagal Bayar (Y) DAN Grade Pinjaman D-G",
                "antecedents": ["riwayat_macet", "grade_buruk"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.90,
                "is_target": True
            },
            {
                "id": "R5",
                "name": "Beban Bunga Tinggi & Rasio Kritis",
                "condition_text": "Suku Bunga > 14% DAN Rasio Cicilan > 45%",
                "antecedents": ["bunga_tinggi", "rasio_cicilan_kritis"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.88,
                "is_target": True
            },
            {
                "id": "R6",
                "name": "Indikasi Gali Lubang Tutup Lubang",
                "condition_text": "Tujuan Konsolidasi/Personal DAN Suku Bunga > 14%",
                "antecedents": ["tujuan_konsumtif", "bunga_tinggi"],
                "consequent": "jebakan_utang",
                "cf_expert": 0.75,
                "is_target": False
            },
            {
                "id": "R7",
                "name": "Risiko Usia Muda Terjebak Utang",
                "condition_text": "Jebakan Utang (R6) DAN Usia <= 21 Tahun",
                "antecedents": ["jebakan_utang", "usia_muda"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.72,
                "is_target": True
            },
            {
                "id": "R8",
                "name": "Riwayat Macet Disertai Cicilan Tinggi",
                "condition_text": "Pernah Gagal Bayar (Y) DAN Rasio Cicilan > 30%",
                "antecedents": ["riwayat_macet", "rasio_cicilan_tinggi"],
                "consequent": "risiko_gagal_bayar",
                "cf_expert": 0.84,
                "is_target": True
            },
            {
                "id": "R9",
                "name": "Kondisi Finansial Sehat & Terkendali",
                "condition_text": "Probabilitas ML < 0.35 DAN Tidak Pernah Macet DAN Rasio <= 20%",
                "antecedents": ["ml_low_risk", "tanpa_riwayat_macet", "rasio_aman"],
                "consequent": "kondisi_aman",
                "cf_expert": 0.82,
                "is_target": False
            },
            {
                "id": "R10",
                "name": "Eskalasi Intervensi Konseling PA",
                "condition_text": "Risiko Gagal Bayar Terdeteksi DAN Pinjaman Besar (> 35% Pemasukan)",
                "antecedents": ["risiko_gagal_bayar", "rasio_cicilan_tinggi"],
                "consequent": "rekomendasi_konseling_pa",
                "cf_expert": 0.92,
                "is_target": False
            }
        ]
        if custom_cf:
            for rule in self.rules:
                if rule["id"] in custom_cf:
                    rule["cf_expert"] = float(custom_cf[rule["id"]])

    def extract_initial_facts(self, data, ml_prob):
        facts = {}
        if ml_prob >= 0.50:
            facts["ml_high_risk"] = round(float(ml_prob), 4)
        if ml_prob < 0.35:
            facts["ml_low_risk"] = round(float(1.0 - ml_prob), 4)

        ratio = data["loan_percent_income"]
        if ratio > 0.30:
            facts["rasio_cicilan_tinggi"] = min(1.0, round(0.6 + (ratio - 0.30), 4))
        if ratio > 0.45:
            facts["rasio_cicilan_kritis"] = min(1.0, round(0.75 + (ratio - 0.45), 4))
        if ratio <= 0.20:
            facts["rasio_aman"] = 0.85

        if data["person_emp_length"] < 1.0:
            facts["kerja_singkat"] = 0.80
        if data["person_home_ownership"] == "RENT":
            facts["status_kos"] = 0.75
        if data["cb_person_default_on_file"] == "Y":
            facts["riwayat_macet"] = 0.95
        else:
            facts["tanpa_riwayat_macet"] = 0.85

        if data["loan_grade"] in ["D", "E", "F", "G"]:
            facts["grade_buruk"] = 0.85
        if data["loan_int_rate"] > 14.0:
            facts["bunga_tinggi"] = min(1.0, round(0.65 + (data["loan_int_rate"] - 14.0) * 0.03, 4))
        if data["loan_intent"] in ["DEBTCONSOLIDATION", "PERSONAL"]:
            facts["tujuan_konsumtif"] = 0.75
        if data["person_age"] <= 21:
            facts["usia_muda"] = 0.75

        return facts

    @staticmethod
    def combine_cf(cf1, cf2):
        return cf1 + cf2 * (1.0 - cf1)

    def infer(self, data, ml_prob):
        facts = self.extract_initial_facts(data, ml_prob)
        fired_rules = []
        target_cfs = []

        changed = True
        visited = set()
        while changed:
            changed = False
            for rule in self.rules:
                if rule["id"] in visited:
                    continue
                if all(ant in facts for ant in rule["antecedents"]):
                    visited.add(rule["id"])
                    changed = True
                    cf_evidence = min(facts[ant] for ant in rule["antecedents"])
                    cf_result = round(cf_evidence * rule["cf_expert"], 4)

                    if rule["consequent"] in facts:
                        facts[rule["consequent"]] = round(
                            self.combine_cf(facts[rule["consequent"]], cf_result), 4
                        )
                    else:
                        facts[rule["consequent"]] = cf_result

                    if rule["is_target"]:
                        target_cfs.append(cf_result)

                    fired_rules.append({
                        "Kode": rule["id"],
                        "Nama Aturan": rule["name"],
                        "Kondisi": rule["condition_text"],
                        "Konklusi": rule["consequent"],
                        "CF Fakta": round(cf_evidence, 4),
                        "CF Pakar": round(rule["cf_expert"], 4),
                        "CF Hasil": cf_result
                    })

        final_risk_cf = 0.0
        for cf_val in target_cfs:
            final_risk_cf = self.combine_cf(final_risk_cf, cf_val)
        final_risk_cf = round(final_risk_cf, 4)

        if final_risk_cf >= 0.75:
            risk_level = "SANGAT TINGGI"
            recommendation = "Tolak pengajuan pinjaman. Wajib konsultasi pengelolaan finansial dengan Dosen PA / Konselor Kemahasiswaan UHO."
        elif final_risk_cf >= 0.50:
            risk_level = "TINGGI"
            recommendation = "Tunda pinjaman. Kurangi nominal pinjaman agar rasio cicilan di bawah 25% uang saku/pendapatan bulanan."
        elif final_risk_cf >= 0.25:
            risk_level = "SEDANG"
            recommendation = "Pertimbangkan dengan hati-hati. Pastikan sumber pelunasan jelas dan hindari tenor berbunga tinggi."
        else:
            risk_level = "RENDAH"
            recommendation = "Risiko terkendali. Tetap disiplin mencatat arus kas bulanan dan bayar cicilan tepat waktu."

        return {
            "final_risk_cf": final_risk_cf,
            "risk_level": risk_level,
            "recommendation": recommendation,
            "fired_rules": fired_rules,
            "all_facts": facts
        }
