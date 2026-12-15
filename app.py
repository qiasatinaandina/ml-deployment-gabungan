
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Aplikasi Machine Learning",
    page_icon="🤖",
    layout="wide"
)

# Lokasi folder dan model
BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_models():
    knn = joblib.load(BASE_DIR / "KNN" / "model_knn_iris.pkl")
    nb = joblib.load(BASE_DIR / "NB" / "model_naive_bayes.pkl")
    regresi = joblib.load(BASE_DIR / "regresi" / "model_regresi_beton.pkl")
    return knn, nb, regresi

try:
    model_knn, model_nb, model_regresi = load_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# Navigasi aplikasi
st.sidebar.title("🤖 Machine Learning")
menu = st.sidebar.radio(
    "Pilih Model:",
    ["Beranda", "KNN", "Naive Bayes", "Regresi Linear"]
)

# BERANDA
if menu == "Beranda":
    st.title("🤖 Aplikasi Gabungan Machine Learning")
    st.write(
        "Aplikasi ini menggabungkan tiga algoritma "
        "Machine Learning dalam satu sistem."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Model 1", "KNN")
    col2.metric("Model 2", "Naive Bayes")
    col3.metric("Model 3", "Linear Regression")

    st.subheader("Daftar Model")
    st.markdown("""
    - **KNN:** Klasifikasi jenis bunga Iris.
    - **Naive Bayes:** Klasifikasi jenis bunga Iris.
    - **Regresi Linear:** Prediksi kuat tekan beton dalam MPa.
    """)

# KNN
elif menu == "KNN":
    st.title("🌸 Klasifikasi Bunga Iris - KNN")
    st.write("Algoritma K-Nearest Neighbors")

    c1, c2 = st.columns(2)

    with c1:
        sl = st.number_input("Sepal Length (cm)", 0.0, value=5.1)
        sw = st.number_input("Sepal Width (cm)", 0.0, value=3.5)

    with c2:
        pl = st.number_input("Petal Length (cm)", 0.0, value=1.4)
        pw = st.number_input("Petal Width (cm)", 0.0, value=0.2)

    if st.button("Prediksi dengan KNN", type="primary"):
        data = pd.DataFrame([{
            "SepalLengthCm": sl,
            "SepalWidthCm": sw,
            "PetalLengthCm": pl,
            "PetalWidthCm": pw
        }])

        hasil = model_knn.predict(data)[0]
        st.success(f"Hasil klasifikasi: {hasil}")

        if hasattr(model_knn, "predict_proba"):
            probabilitas = model_knn.predict_proba(data)[0]
            tabel = pd.DataFrame({
                "Jenis Bunga": model_knn.classes_,
                "Probabilitas (%)": (probabilitas * 100).round(2)
            })
            st.dataframe(tabel, use_container_width=True)

# NAIVE BAYES
elif menu == "Naive Bayes":
    st.title("🌸 Klasifikasi Bunga Iris - Naive Bayes")
    st.write("Algoritma Gaussian Naive Bayes")

    c1, c2 = st.columns(2)

    with c1:
        sl = st.number_input("Sepal Length (cm)", 0.0, value=5.1, key="nb_sl")
        sw = st.number_input("Sepal Width (cm)", 0.0, value=3.5, key="nb_sw")

    with c2:
        pl = st.number_input("Petal Length (cm)", 0.0, value=1.4, key="nb_pl")
        pw = st.number_input("Petal Width (cm)", 0.0, value=0.2, key="nb_pw")

    if st.button("Prediksi dengan Naive Bayes", type="primary"):
        data = pd.DataFrame([{
            "sepal_length": sl,
            "sepal_width": sw,
            "petal_length": pl,
            "petal_width": pw
        }])

        hasil = model_nb.predict(data)[0]
        st.success(f"Hasil klasifikasi: {hasil}")

        probabilitas = model_nb.predict_proba(data)[0]
        tabel = pd.DataFrame({
            "Jenis Bunga": model_nb.classes_,
            "Probabilitas (%)": (probabilitas * 100).round(2)
        })
        st.dataframe(tabel, use_container_width=True)

# REGRESI LINEAR
elif menu == "Regresi Linear":
    st.title("🏗️ Prediksi Kuat Tekan Beton")
    st.write("Algoritma Linear Regression")

    c1, c2 = st.columns(2)

    with c1:
        semen = st.number_input("Semen (kg/m³)", 0.0, value=300.0)
        slag = st.number_input("Blast Furnace Slag (kg/m³)", 0.0, value=100.0)
        fly_ash = st.number_input("Fly Ash (kg/m³)", 0.0, value=50.0)
        air = st.number_input("Air (kg/m³)", 0.0, value=180.0)

    with c2:
        superplasticizer = st.number_input(
            "Superplasticizer (kg/m³)", 0.0, value=5.0
        )
        coarse = st.number_input("Coarse Aggregate (kg/m³)", 0.0, value=1000.0)
        fine = st.number_input("Fine Aggregate (kg/m³)", 0.0, value=700.0)
        umur = st.number_input("Umur Beton (hari)", 1, 365, 28)

    if st.button("Prediksi Kuat Tekan Beton", type="primary"):
        data = pd.DataFrame([{
            "semen": semen,
            "blast_furnace_slag": slag,
            "fly_ash": fly_ash,
            "air": air,
            "superplasticizer": superplasticizer,
            "coarse_aggregate": coarse,
            "fine_aggregate": fine,
            "umur_hari": umur
        }])

        hasil = model_regresi.predict(data)[0]

        st.success("Prediksi berhasil!")
        st.metric("Prediksi Kuat Tekan Beton", f"{hasil:.2f} MPa")

        st.caption(
            "Hasil merupakan estimasi model Linear Regression, "
            "bukan pengganti pengujian laboratorium beton."
        )
