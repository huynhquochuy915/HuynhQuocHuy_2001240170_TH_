import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)

rows = []
for test_size in [0.2, 0.3, 0.4, 0.5]:
    for seed in [0, 42, 100]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed)
        model.fit(X_train, y_train)
        rows.append({"test_size": test_size, "random_state": seed,
                     "train_acc": model.score(X_train, y_train),
                     "test_acc": model.score(X_test, y_test)})

result = pd.DataFrame(rows)
print(result.round(4).to_string(index=False))
print("\nAccuracy trung bình theo test_size:")
print(result.groupby("test_size")["test_acc"].mean().round(4))
print(f"\nKiểm định chéo 5-fold: {cross_val_score(model, X, y, cv=5).mean():.4f}")
