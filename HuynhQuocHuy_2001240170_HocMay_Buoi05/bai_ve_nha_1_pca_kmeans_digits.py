import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, adjusted_rand_score

X, y = load_digits(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print("Tổng phương sai giữ lại:", pca.explained_variance_ratio_.sum())

kmeans = KMeans(n_clusters=10, n_init=10, random_state=42)
cum = kmeans.fit_predict(X_pca)

cm = confusion_matrix(y, cum)
hang, cot = linear_sum_assignment(-cm)
doi = {c: h for h, c in zip(hang, cot)}
du_doan = np.array([doi[c] for c in cum])

print(f"Độ chính xác: {accuracy_score(y, du_doan) * 100:.2f}%")
print(f"Adjusted Rand Index: {adjusted_rand_score(y, cum):.4f}")
print(confusion_matrix(y, du_doan))

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].scatter(X_pca[:, 0], X_pca[:, 1], c=du_doan, cmap="tab10", s=10)
tam = kmeans.cluster_centers_
ax[0].scatter(tam[:, 0], tam[:, 1], c="black", marker="X", s=120)
ax[0].set_title("Cụm K-Means")
diem = ax[1].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab10", s=10)
ax[1].set_title("Nhãn thực tế")
fig.colorbar(diem, ax=ax)
plt.show()
