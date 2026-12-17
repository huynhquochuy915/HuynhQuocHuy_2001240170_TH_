import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def tao_du_lieu(n, nhieu, seed=0):
    rng = np.random.default_rng(seed)
    dien_tich = rng.uniform(30, 200, n)
    gia = 300 + 25 * dien_tich + rng.normal(0, nhieu, n)
    return pd.DataFrame({"dien_tich": dien_tich, "gia_ban": gia})


def huan_luyen(df, cot_x):
    X = df[cot_x]
    y = df["gia_ban"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return model, mse, r2, X_test, y_test, y_pred


# Câu 1: hồi quy đơn, 100 mẫu, nhiễu nhỏ
df1 = tao_du_lieu(100, 200)
model, mse, r2, X_test, y_test, y_pred = huan_luyen(df1, ["dien_tich"])
print("Câu 1")
print("Intercept:", model.intercept_, "| Slope:", model.coef_[0])
print("MSE:", mse, "| R2:", r2)

plt.scatter(X_test, y_test, color="blue", label="Thực tế")
plt.plot(X_test, y_pred, color="red", label="Dự đoán")
plt.xlabel("Diện tích (m2)")
plt.ylabel("Giá bán (triệu VND)")
plt.title("Giá nhà theo diện tích")
plt.legend()
plt.show()

# Câu 2: thay đổi số lượng dữ liệu và độ nhiễu
print("\nCâu 2")
for n in [50, 500, 5000]:
    for nhieu in [200, 800]:
        _, mse, r2, *_ = huan_luyen(tao_du_lieu(n, nhieu), ["dien_tich"])
        print(f"n={n:5d} nhiễu={nhieu:4d} -> MSE={mse:12.2f} R2={r2:.4f}")

# Câu 3: thêm biến đầu vào
rng = np.random.default_rng(1)
n = 500
df3 = pd.DataFrame({
    "dien_tich": rng.uniform(30, 200, n),
    "so_phong": rng.integers(1, 6, n),
    "tuoi_nha": rng.integers(0, 30, n),
    "khoang_cach": rng.uniform(1, 20, n),
})
df3["gia_ban"] = (300 + 25 * df3["dien_tich"] + 120 * df3["so_phong"]
                  - 15 * df3["tuoi_nha"] - 40 * df3["khoang_cach"]
                  + rng.normal(0, 200, n))

print("\nCâu 3")
_, mse_a, r2_a, *_ = huan_luyen(df3, ["dien_tich"])
model3, mse_b, r2_b, *_ = huan_luyen(df3, ["dien_tich", "so_phong", "tuoi_nha", "khoang_cach"])
print(f"1 biến : MSE={mse_a:.2f} R2={r2_a:.4f}")
print(f"4 biến : MSE={mse_b:.2f} R2={r2_b:.4f}")
print("Hệ số:", model3.coef_.round(2))
