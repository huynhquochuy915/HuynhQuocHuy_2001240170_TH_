import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
acc_goc = accuracy_score(y_test, model.predict(X_test))

lda = LDA(n_components=9)
X_train_lda = lda.fit_transform(X_train, y_train)
X_test_lda = lda.transform(X_test)

model_lda = LogisticRegression(max_iter=5000)
model_lda.fit(X_train_lda, y_train)
y_pred = model_lda.predict(X_test_lda)
acc_lda = accuracy_score(y_test, y_pred)

print(classification_report(y_test, y_pred))
print(f"Dữ liệu gốc (64 chiều): {acc_goc * 100:.2f}%")
print(f"Sau LDA (9 chiều): {acc_lda * 100:.2f}%")

plt.bar(["Gốc (64 chiều)", "LDA (9 chiều)"], [acc_goc, acc_lda])
plt.ylim(0.8, 1)
plt.ylabel("Accuracy")
plt.show()
