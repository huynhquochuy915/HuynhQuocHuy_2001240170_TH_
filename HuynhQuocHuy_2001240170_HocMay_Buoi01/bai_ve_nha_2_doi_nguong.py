import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

rng = np.random.default_rng(42)
n = 300
bmi = rng.normal(25, 5, n).clip(15, 45)
y = rng.binomial(1, 1 / (1 + np.exp(-0.5 * (bmi - 27))))
X = bmi.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression().fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]

nguong = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
ds_acc, ds_pre, ds_rec = [], [], []

for t in nguong:
    y_pred = (prob >= t).astype(int)
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    ds_acc.append(acc)
    ds_pre.append(pre)
    ds_rec.append(rec)
    print(f"Ngưỡng {t}: acc={acc:.3f} precision={pre:.3f} recall={rec:.3f}")
    print(confusion_matrix(y_test, y_pred))

plt.plot(nguong, ds_acc, marker="o", label="Accuracy")
plt.plot(nguong, ds_pre, marker="s", label="Precision")
plt.plot(nguong, ds_rec, marker="^", label="Recall")
plt.xlabel("Ngưỡng xác suất")
plt.ylabel("Giá trị")
plt.legend()
plt.title("Ảnh hưởng của ngưỡng dự đoán")
plt.show()
