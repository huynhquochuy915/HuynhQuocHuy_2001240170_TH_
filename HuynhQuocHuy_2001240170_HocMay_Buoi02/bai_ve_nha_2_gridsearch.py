from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.2, random_state=42, stratify=cancer.target)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1, "scale"],
    "kernel": ["linear", "rbf", "poly"],
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("Tham số tốt nhất:", grid.best_params_)
print(f"Accuracy CV tốt nhất: {grid.best_score_:.4f}")

best = grid.best_estimator_
y_pred = best.predict(X_test)
print(f"Accuracy trên tập test: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=cancer.target_names))

base = SVC().fit(X_train, y_train)
print(f"Mô hình mặc định: {accuracy_score(y_test, base.predict(X_test)):.4f}")
