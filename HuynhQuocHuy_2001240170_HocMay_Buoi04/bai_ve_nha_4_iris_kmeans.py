import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, adjusted_rand_score

iris = load_iris()
X, y = iris.data, iris.target

cum = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

cm = confusion_matrix(y, cum)
hang, cot = linear_sum_assignment(-cm)
doi = {c: h for h, c in zip(hang, cot)}
du_doan = np.array([doi[c] for c in cum])

print(f"Độ chính xác: {accuracy_score(y, du_doan) * 100:.2f}%")
print(f"Adjusted Rand Index: {adjusted_rand_score(y, cum):.4f}")
print(pd.DataFrame(confusion_matrix(y, du_doan), index=iris.target_names, columns=iris.target_names))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(X[:, 2], X[:, 3], c=du_doan, cmap="viridis")
ax[0].set_title("Kết quả K-Means")
ax[1].scatter(X[:, 2], X[:, 3], c=y, cmap="viridis")
ax[1].set_title("Nhãn thực tế")
for a in ax:
    a.set_xlabel("Chiều dài cánh hoa")
    a.set_ylabel("Chiều rộng cánh hoa")
plt.show()
