import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = load_iris()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lda = LDA(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)
print("Tỷ lệ phương sai giữ lại bởi mỗi thành phần chính:", lda.explained_variance_ratio_)

plt.figure(figsize=(8, 6))
plt.scatter(X_lda[:, 0], X_lda[:, 1], c=y, cmap='viridis', s=50, alpha=0.7)
plt.xlabel("Thành phần phân biệt 1")
plt.ylabel("Thành phần phân biệt 2")
plt.title("Dữ liệu Iris sau khi giảm chiều bằng LDA")
plt.colorbar()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X_lda, y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Độ chính xác của mô hình Logistic Regression sau khi giảm chiều bằng LDA:", accuracy)
