
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# Membaca dataset
df_iris = pd.read_csv("iris.csv")

# Memisahkan fitur dan target
X = df_iris.drop(columns=["class"])
y = df_iris["class"]

# Membagi data: 80% training dan 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=21
)

# Membuat dan melatih model Gaussian Naive Bayes
model = GaussianNB()
model.fit(X_train, y_train)

# Testing model
y_pred = model.predict(X_test)

# Evaluasi model
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Menyimpan model
joblib.dump(model, "model_naive_bayes.pkl")

print("\nModel berhasil disimpan!")
