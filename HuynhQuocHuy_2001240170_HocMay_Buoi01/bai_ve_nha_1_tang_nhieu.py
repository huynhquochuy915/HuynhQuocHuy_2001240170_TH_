import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

muc_nhieu = [0.1, 0.5, 1, 2, 5, 10]
ds_mse, ds_r2 = [], []

for nhieu in muc_nhieu:
    np.random.seed(0)
    x = 2 * np.random.rand(200, 1)
    y = 4 + 3 * x + nhieu * np.random.randn(200, 1)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    ds_mse.append(mse)
    ds_r2.append(r2)
    print(f"nhiễu={nhieu:5} | slope={model.coef_[0][0]:.3f} | MSE={mse:.3f} | R2={r2:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(muc_nhieu, ds_mse, marker="o")
ax[0].set_xlabel("Độ nhiễu")
ax[0].set_ylabel("MSE")
ax[1].plot(muc_nhieu, ds_r2, marker="o", color="green")
ax[1].set_xlabel("Độ nhiễu")
ax[1].set_ylabel("R2")
plt.tight_layout()
plt.show()
