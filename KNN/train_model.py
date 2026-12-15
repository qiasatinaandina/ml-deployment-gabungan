
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Membaca dataset
df = pd.read_csv("Iris.csv")

# 2. Menentukan fitur dan target
X = df[
    [
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm"
    ]
]

y = df["Species"]

# 3. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0,
    stratify=y
)

# 4. Membuat pipeline scaling dan KNN
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(metric="euclidean"))
])

# 5. Mencari nilai K terbaik
parameter = {
    "knn__n_neighbors": list(range(1, 20))
}

grid = GridSearchCV(
    pipeline,
    parameter,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

# 6. Mengambil model terbaik
model = grid.best_estimator_

# 7. Evaluasi menggunakan data testing
y_pred = model.predict(X_test)

print("K terbaik:", grid.best_params_["knn__n_neighbors"])
print("Akurasi:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Menyimpan model
joblib.dump(model, "model_knn_iris.pkl")

print("\nModel KNN berhasil disimpan!")
