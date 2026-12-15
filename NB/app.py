
import streamlit as st
import pandas as pd
import joblib

# Memuat model
model = joblib.load("model_naive_bayes.pkl")

st.set_page_config(
    page_title="Klasifikasi Bunga Iris",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Klasifikasi Bunga Iris")
st.write(
    "Aplikasi Machine Learning untuk mengklasifikasikan "
    "jenis bunga Iris menggunakan Gaussian Naive Bayes."
)

st.divider()

st.subheader("Masukkan Karakteristik Bunga")

sepal_length = st.number_input(
    "Sepal Length (cm)", 4.3, 7.9, 5.1, step=0.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", 2.0, 4.4, 3.5, step=0.1
)

petal_length = st.number_input(
    "Petal Length (cm)", 1.0, 6.9, 1.4, step=0.1
)

petal_width = st.number_input(
    "Petal Width (cm)", 0.1, 2.5, 0.2, step=0.1
)

if st.button("Prediksi Jenis Bunga", type="primary"):

    data_baru = pd.DataFrame([{
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }])

    hasil = model.predict(data_baru)[0]

    st.success("Prediksi berhasil dilakukan!")

    st.metric(
        label="Hasil Klasifikasi",
        value=hasil
    )

    st.write("Probabilitas setiap kelas:")

    probabilitas = model.predict_proba(data_baru)[0]

    hasil_prob = pd.DataFrame({
        "Jenis Bunga": model.classes_,
        "Probabilitas": probabilitas
    })

    hasil_prob["Probabilitas"] = (
        hasil_prob["Probabilitas"] * 100
    ).round(2)

    st.dataframe(hasil_prob, use_container_width=True)

    st.bar_chart(
        hasil_prob.set_index("Jenis Bunga")
    )

st.divider()

st.caption("Algoritma: Gaussian Naive Bayes")
