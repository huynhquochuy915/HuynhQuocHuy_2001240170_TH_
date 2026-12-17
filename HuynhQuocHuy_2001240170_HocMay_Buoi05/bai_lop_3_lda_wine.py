import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

data = load_wine()
y = data.target
X = StandardScaler().fit_transform(data.data)

toi_da = min(X.shape[1], len(data.target_names) - 1)
print("Số thành phần tối đa của LDA:", toi_da)

for k in range(1, toi_da + 1):
    model = make_pipeline(StandardScaler(), LDA(n_components=k), LogisticRegression())
    print(f"{k} thành phần: accuracy 5-fold = {cross_val_score(model, data.data, y, cv=5).mean():.4f}")

lda = LDA(n_components=toi_da)
X_lda = lda.fit_transform(X, y)
print("Tỷ lệ phương sai giữ lại:", lda.explained_variance_ratio_)
print("Tổng:", lda.explained_variance_ratio_.sum())

plt.figure(figsize=(8, 6))
for i, ten in enumerate(data.target_names):
    plt.scatter(X_lda[y == i, 0], X_lda[y == i, 1], label=ten)
plt.xlabel("LD1")
plt.ylabel("LD2")
plt.title("Wine sau khi giảm chiều bằng LDA")
plt.legend()
plt.show()
