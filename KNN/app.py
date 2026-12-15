
import streamlit as st
import pandas as pd
import joblib

# Memuat model
model = joblib.load("model_knn_iris.pkl")

st.set_page_config(
    page_title="Klasifikasi Bunga Iris - KNN",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Klasifikasi Bunga Iris")
st.subheader("Menggunakan Algoritma K-Nearest Neighbors")

st.write(
    "Masukkan karakteristik bunga untuk mengetahui "
    "jenis bunga Iris berdasarkan model KNN."
)

st.divider()

st.subheader("Input Karakteristik Bunga")

sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    value=5.1,
    step=0.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    value=3.5,
    step=0.1
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    value=1.4,
    step=0.1
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    value=0.2,
    step=0.1
)

if st.button("Prediksi Jenis Bunga", type="primary"):

    data_baru = pd.DataFrame([{
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width
    }])

    hasil = model.predict(data_baru)[0]

    probabilitas = model.predict_proba(data_baru)[0]

    st.success("Prediksi berhasil!")

    st.metric(
        "Hasil Klasifikasi",
        hasil
    )

    st.subheader("Probabilitas Klasifikasi")

    hasil_prob = pd.DataFrame({
        "Jenis Bunga": model.classes_,
        "Probabilitas (%)": probabilitas * 100
    })

    hasil_prob["Probabilitas (%)"] = (
        hasil_prob["Probabilitas (%)"].round(2)
    )

    st.dataframe(
        hasil_prob,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        hasil_prob.set_index("Jenis Bunga")
    )

    st.caption(
        f"Algoritma: KNN | "
        f"K terbaik: {model.named_steps['knn'].n_neighbors} | "
        "Distance: Euclidean"
    )

st.divider()

st.caption("Machine Learning - Klasifikasi Dataset Iris")
