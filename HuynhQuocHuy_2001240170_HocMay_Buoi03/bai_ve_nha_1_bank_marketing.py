import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             classification_report, confusion_matrix)

FILE = "bank_marketing.csv"
URL = "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv"
if not os.path.exists(FILE):
    pd.read_csv(URL, sep=";").to_csv(FILE, sep=";", index=False)
df = pd.read_csv(FILE, sep=";")
print(df.shape)
print(df["y"].value_counts())

y = (df["y"] == "yes").astype(int)
X = df.drop(columns=["y", "duration"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

cat_cols = X.select_dtypes(exclude="number").columns
preprocess = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
    remainder="passthrough")

models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
}
result = []
for name, clf in models.items():
    model = make_pipeline(preprocess, clf)
    y_pred = model.fit(X_train, y_train).predict(X_test)
    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred))
    print("Ma trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))
    result.append({"Mô hình": name,
                   "Accuracy": accuracy_score(y_test, y_pred),
                   "Recall (yes)": recall_score(y_test, y_pred),
                   "F1 (yes)": f1_score(y_test, y_pred)})

print("\nSo sánh 2 mô hình:")
print(pd.DataFrame(result).round(4).to_string(index=False))
print(f"Mốc so sánh (luôn đoán 'no'): {1 - y_test.mean():.4f}")
