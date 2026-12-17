import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

data = load_iris()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Tỷ lệ phương sai giữ lại bởi mỗi thành phần chính:", pca.explained_variance_ratio_)
print("Tổng tỷ lệ phương sai giữ lại:", sum(pca.explained_variance_ratio_))

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel("Thành phần chính 1")
plt.ylabel("Thành phần chính 2")
plt.colorbar()
plt.title("Dữ liệu Iris sau khi giảm chiều bằng PCA")
plt.show()
