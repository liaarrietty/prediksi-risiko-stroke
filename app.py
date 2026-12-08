# ==========================================
# APLIKASI STREAMLIT
# Prediksi Risiko Stroke
# ==========================================

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🩺", layout="centered")

@st.cache_resource
def load_package():
    kandidat = list(Path(__file__).parent.rglob("*.joblib"))
    if not kandidat:
        daftar_file = [
            str(p.relative_to(Path(__file__).parent))
            for p in Path(__file__).parent.rglob("*")
            if p.is_file()
        ]
        raise FileNotFoundError(f"File .joblib belum ada di GitHub. Isi repo: {daftar_file}")
    return joblib.load(kandidat[0])

package = load_package()
models = package["models"]
feature_columns = package["feature_columns"]

st.title("🧠 Prediksi Risiko Stroke")
st.write("Alat bantu skrining awal berbasis Machine Learning untuk tugas praktikum Sains Data. **Bukan pengganti diagnosis dokter.**")

with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    nama_model = st.selectbox("Pilih Model", list(models),
                              index=list(models).index(package["model_name"]))
    threshold = st.slider("Ambang (threshold) risiko stroke", 0.1, 0.9,
                          float(package["threshold"]), 0.05,
                          help="Makin rendah ambang = Recall naik (lebih sensitif), tetapi alarm palsu (False Positive) bertambah.")

st.subheader("📋 Data Faktor Kesehatan Pasien")
c1, c2 = st.columns(2)
gender = c1.selectbox("Jenis kelamin", ["Female", "Male"])
age = c2.number_input("Usia (tahun)", 0.0, 120.0, 50.0, 1.0)
hypertension = c1.selectbox("Riwayat hipertensi", [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
heart_disease = c2.selectbox("Riwayat penyakit jantung", [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
ever_married = c1.selectbox("Pernah menikah", ["Yes", "No"])
work_type = c2.selectbox("Jenis pekerjaan",
                         ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence = c1.selectbox("Tipe tempat tinggal", ["Urban", "Rural"])
glucose = c2.number_input("Rata-rata kadar glukosa (mg/dL)", 40.0, 400.0, 100.0, 1.0)
bmi = c1.number_input("Indeks Massa Tubuh (BMI)", 10.0, 100.0, 28.0, 0.1)
smoking = c2.selectbox("Status merokok",
                       ["never smoked", "formerly smoked", "smokes", "Unknown"])

if st.button("🔍 Prediksi Risiko", type="primary", use_container_width=True):
    if age < 17 and ever_married == "Yes":
        st.warning("Catatan: Usia pasien di bawah 17 tahun namun status pernikahan 'Yes'. Pastikan data sudah sesuai.")

    data = pd.DataFrame([{
        "gender": gender, "age": age, "hypertension": hypertension,
        "heart_disease": heart_disease, "ever_married": ever_married,
        "work_type": work_type, "Residence_type": residence,
        "avg_glucose_level": glucose, "bmi": bmi, "smoking_status": smoking,
    }])
    proba = models[nama_model].predict_proba(data[feature_columns])[0, 1]
    st.divider()
    st.metric(f"Skor Probabilitas Stroke ({nama_model})", f"{proba:.1%}")
    if proba >= threshold:
        st.error("⚠️ **Risiko TINGGI** menurut model pada ambang ini. Disarankan pemeriksaan medis lanjutan.")
    else:
        st.success("✅ **Risiko RENDAH** menurut model pada ambang ini. Tetap jaga pola hidup sehat.")
    st.caption("Catatan: Skor probabilitas berasal dari model yang dilatih dengan class_weight='balanced', "
               "sehingga nilainya lebih tinggi dibanding prevalensi populasi asli (sekitar 4,9%).")
