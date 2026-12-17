import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X = StandardScaler().fit_transform(load_wine().data)
pca = PCA().fit(X)

ti_le = pca.explained_variance_ratio_
tich_luy = np.cumsum(ti_le)
for i, (a, b) in enumerate(zip(ti_le, tich_luy), 1):
    print(f"PC{i}: {a:.4f}  tích lũy: {b:.4f}")

so_tp = int(np.argmax(tich_luy >= 0.95)) + 1
print(f"Cần {so_tp} thành phần chính để giữ ít nhất 95% phương sai")

x = range(1, len(ti_le) + 1)
plt.figure(figsize=(9, 5))
plt.bar(x, ti_le, alpha=0.6, label="Từng thành phần")
plt.plot(x, ti_le, marker="o", label="Scree plot")
plt.step(x, tich_luy, where="mid", color="green", label="Tích lũy")
plt.axhline(0.95, color="red", linestyle="--", label="95%")
plt.axvline(so_tp, color="gray", linestyle=":")
plt.xlabel("Thành phần chính")
plt.ylabel("Tỷ lệ phương sai")
plt.legend()
plt.show()
