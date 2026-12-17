import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

digits = load_digits()
X, y = digits.data, digits.target
print(X.shape, len(set(y)))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
    "SVM poly": SVC(kernel="poly"),
    "SVM rbf": SVC(kernel="rbf"),
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (ten, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{ten:10s}: accuracy = {acc:.4f}")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{ten} - acc={acc:.3f}")
plt.tight_layout()
plt.show()
