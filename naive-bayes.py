import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib

print("Current working directory:", os.getcwd())

# Load dataset
data = pd.read_csv("transfusion.data")
data.columns = ["Recency", "Frequency", "Monetary", "Time", "Donated"]

# Ubah semua kolom jadi numerik
data = data.apply(pd.to_numeric, errors='coerce')

# Split data
X = data.drop("Donated", axis=1)
y = data["Donated"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nSebelum SMOTE:", y_train.value_counts().to_dict())
print("Sesudah SMOTE:", y_train_res.value_counts().to_dict())

# Model
model = GaussianNB()
model.fit(X_train_res, y_train_res)

# Prediksi
y_pred = model.predict(X_test)

# 💡 Hitung akurasi dalam persen
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\n🎯 Akurasi Model: {accuracy:.2f}%")

# Laporan
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix Setelah SMOTE")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

# Korelasi antar fitur
plt.figure()
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi Antar Fitur")
plt.savefig("correlation_heatmap.png")
plt.close()

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5)
cv_mean = np.mean(cv_scores) * 100
print(f"\n🔁 Cross Validation Mean Accuracy: {cv_mean:.2f}%")

# Simpan model
save_path = "gaussian_nb_model.pkl"
joblib.dump(model, save_path)
print(f"\n✅ Model berhasil disimpan di: {os.path.abspath(save_path)}")
