import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Câu 1: tìm K tối ưu
ks = range(1, 26)
acc_raw, acc_scaled = [], []
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    acc_raw.append(accuracy_score(y_test, m.predict(X_test)))
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
    acc_scaled.append(accuracy_score(y_test, m.predict(X_test_s)))

best_k = ks[int(np.argmax(acc_raw))]
print(f"K tốt nhất (chưa chuẩn hóa): {best_k}, acc = {max(acc_raw):.4f}")

# Câu 2: so sánh có/không chuẩn hóa
best_k_s = ks[int(np.argmax(acc_scaled))]
print(f"K tốt nhất (đã chuẩn hóa): {best_k_s}, acc = {max(acc_scaled):.4f}")

plt.plot(ks, acc_raw, marker="o", label="Chưa chuẩn hóa")
plt.plot(ks, acc_scaled, marker="s", label="Đã chuẩn hóa")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("Accuracy theo K")
plt.legend()
plt.show()

# Câu 3: các loại khoảng cách
print("\nSo sánh khoảng cách (K=5, dữ liệu đã chuẩn hóa)")
cau_hinh = [
    ("euclidean", {"metric": "euclidean"}),
    ("manhattan", {"metric": "manhattan"}),
    ("minkowski p=3", {"metric": "minkowski", "p": 3}),
    ("chebyshev", {"metric": "chebyshev"}),
]
for ten, tham_so in cau_hinh:
    m = KNeighborsClassifier(n_neighbors=5, **tham_so).fit(X_train_s, y_train)
    print(f"{ten:15s}: {accuracy_score(y_test, m.predict(X_test_s)):.4f}")
