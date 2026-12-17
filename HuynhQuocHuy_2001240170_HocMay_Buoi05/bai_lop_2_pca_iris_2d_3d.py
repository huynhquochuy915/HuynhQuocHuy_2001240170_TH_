import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_iris()
X = StandardScaler().fit_transform(data.data)
y = data.target

pca2 = PCA(n_components=2)
pca3 = PCA(n_components=3)
X2 = pca2.fit_transform(X)
X3 = pca3.fit_transform(X)

print("PCA 2D:", pca2.explained_variance_ratio_, "tổng:", round(pca2.explained_variance_ratio_.sum(), 4))
print("PCA 3D:", pca3.explained_variance_ratio_, "tổng:", round(pca3.explained_variance_ratio_.sum(), 4))
chenh = pca3.explained_variance_ratio_.sum() - pca2.explained_variance_ratio_.sum()
print(f"Thêm chiều thứ 3 giữ thêm được {chenh * 100:.2f}% phương sai")

fig = plt.figure(figsize=(13, 5))
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
for i, ten in enumerate(data.target_names):
    ax1.scatter(X2[y == i, 0], X2[y == i, 1], label=ten)
    ax2.scatter(X3[y == i, 0], X3[y == i, 1], X3[y == i, 2], label=ten)
ax1.set_title("PCA 2D")
ax1.set_xlabel("PC1")
ax1.set_ylabel("PC2")
ax1.legend()
ax2.set_title("PCA 3D")
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_zlabel("PC3")
ax2.legend()
plt.show()
