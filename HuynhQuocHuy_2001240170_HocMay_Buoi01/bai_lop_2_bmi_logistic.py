import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

rng = np.random.default_rng(42)
n = 300
bmi = rng.normal(25, 5, n).clip(15, 45)
xac_suat = 1 / (1 + np.exp(-0.5 * (bmi - 27)))
mac_benh = rng.binomial(1, xac_suat)

X = bmi.reshape(-1, 1)
y = mac_benh

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = LogisticRegression()
model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\n5 mẫu đầu: BMI | xác suất | nhãn dự đoán | nhãn thật")
for b, p, yp, yt in list(zip(X_test[:, 0], prob, y_pred, y_test))[:5]:
    print(f"{b:6.2f} | {p:.3f} | {yp} | {yt}")

x_line = np.linspace(15, 45, 300).reshape(-1, 1)
p_line = model.predict_proba(x_line)[:, 1]

plt.scatter(X_train, y_train, color="blue", alpha=0.5, label="Train")
plt.scatter(X_test, y_test, color="orange", alpha=0.8, label="Test")
plt.plot(x_line, p_line, color="red", label="Đường logistic")
plt.axhline(0.5, color="gray", linestyle="--")
plt.xlabel("BMI")
plt.ylabel("Xác suất mắc bệnh")
plt.title("Hồi quy logistic: BMI và khả năng mắc bệnh")
plt.legend()
plt.show()
