
import streamlit as st
import pandas as pd
import joblib

# Memuat model
model = joblib.load("model_regresi_beton.pkl")

st.set_page_config(
    page_title="Prediksi Kuat Tekan Beton",
    page_icon="🏗️",
    layout="centered"
)

st.title("🏗️ Prediksi Kuat Tekan Beton")
st.write(
    "Aplikasi Machine Learning untuk memprediksi "
    "kuat tekan beton menggunakan Linear Regression."
)

st.divider()

st.subheader("Masukkan Komposisi Beton")

semen = st.number_input("Semen (kg/m³)", min_value=0.0, value=300.0)
slag = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, value=100.0)
fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, value=50.0)
air = st.number_input("Air (kg/m³)", min_value=0.0, value=180.0)
superplasticizer = st.number_input(
    "Superplasticizer (kg/m³)", min_value=0.0, value=5.0
)
coarse = st.number_input(
    "Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0
)
fine = st.number_input(
    "Fine Aggregate (kg/m³)", min_value=0.0, value=700.0
)
umur = st.number_input(
    "Umur Beton (hari)", min_value=1, max_value=365, value=28
)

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

    hasil = model.predict(data)[0]

    st.success("Prediksi berhasil dilakukan!")

    st.metric(
        label="Prediksi Kuat Tekan Beton",
        value=f"{hasil:.2f} MPa"
    )

    st.caption(
        "Hasil merupakan estimasi model Linear Regression, "
        "bukan pengganti pengujian laboratorium beton."
    )
