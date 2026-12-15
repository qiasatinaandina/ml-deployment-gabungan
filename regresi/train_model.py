
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Membaca dataset
df = pd.read_excel("Concrete_Data.xls")

df.columns = [
    "semen",
    "blast_furnace_slag",
    "fly_ash",
    "air",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "umur_hari",
    "kuat_tekan_mpa"
]

# Menghapus data duplikat
df = df.drop_duplicates()

# Menentukan fitur dan target
X = df.drop(columns="kuat_tekan_mpa")
y = df["kuat_tekan_mpa"]

# Membagi data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Training model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluasi
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2:", r2_score(y_test, y_pred))

# Menyimpan model
joblib.dump(model, "model_regresi_beton.pkl")

print("Model berhasil disimpan!")
