import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.2, random_state=42, stratify=cancer.target)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

kernels = ["linear", "poly", "rbf", "sigmoid"]
ds_acc = []
print(f"{'kernel':8s} {'acc':>7s} {'prec':>7s} {'recall':>7s} {'f1':>7s}")
for kernel in kernels:
    model = SVC(kernel=kernel).fit(X_train, y_train)
    p = model.predict(X_test)
    acc = accuracy_score(y_test, p)
    ds_acc.append(acc)
    print(f"{kernel:8s} {acc:7.4f} {precision_score(y_test, p):7.4f} "
          f"{recall_score(y_test, p):7.4f} {f1_score(y_test, p):7.4f}")

plt.bar(kernels, ds_acc, color="steelblue")
plt.ylim(0.8, 1.0)
plt.ylabel("Accuracy")
plt.title("So sánh các kernel của SVM")
plt.show()
