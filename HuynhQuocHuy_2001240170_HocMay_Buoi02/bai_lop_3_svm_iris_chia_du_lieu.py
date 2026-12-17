import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X, y = iris.data, iris.target

ti_le = [0.1, 0.2, 0.3, 0.4, 0.5]

print("test_size | accuracy (kernel rbf)")
for t in ti_le:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=t, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = SVC(kernel="rbf", C=1, gamma="scale").fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{t:9.1f} | {acc:.4f}")

print("\nThay đổi random_state (test_size=0.2)")
ds_acc = []
for rs in range(10):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=rs, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = SVC(kernel="rbf").fit(X_train, y_train)
    ds_acc.append(accuracy_score(y_test, model.predict(X_test)))
print("Accuracy:", np.round(ds_acc, 3))
print(f"Trung bình = {np.mean(ds_acc):.4f}, độ lệch chuẩn = {np.std(ds_acc):.4f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
y_pred = SVC(kernel="rbf").fit(X_train, y_train).predict(X_test)
print("\nChi tiết với test_size=0.2")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))
