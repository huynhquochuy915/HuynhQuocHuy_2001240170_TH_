import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.preprocessing import Binarizer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

X, y = load_iris(return_X_y=True)

models = {
    "Gaussian": GaussianNB(),
    "Multinomial": MultinomialNB(),
    "Bernoulli (mặc định)": BernoulliNB(),
    "Bernoulli (ngưỡng 3.0)": make_pipeline(Binarizer(threshold=3.0), BernoulliNB()),
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
for name, model in models.items():
    y_pred = model.fit(X_train, y_train).predict(X_test)
    print(f"\n===== {name} Naive Bayes =====")
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Ma trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))

rows = []
for test_size in [0.2, 0.3, 0.4, 0.5]:
    for seed in [0, 42, 100]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed)
        row = {"test_size": test_size, "random_state": seed}
        for name, model in models.items():
            row[name] = model.fit(X_train, y_train).score(X_test, y_test)
        rows.append(row)
print("\nAccuracy theo cách chia dữ liệu:")
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\nKiểm định chéo 5-fold (accuracy trung bình):")
for name, model in models.items():
    print(f"  {name}: {cross_val_score(model, X, y, cv=5).mean():.4f}")
