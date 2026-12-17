import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FILE = "sms.tsv"
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
if not os.path.exists(FILE):
    pd.read_csv(URL, sep="\t", header=None, quoting=3).to_csv(
        FILE, sep="\t", header=False, index=False, quoting=3)

df = pd.read_csv(FILE, sep="\t", header=None, names=["label", "text"], quoting=3)
print(df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))
print("Ma trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))

mails = ["Congratulations! You have won a free prize. Call now to claim.",
         "Are we still meeting for lunch tomorrow?"]
for mail, label in zip(mails, model.predict(mails)):
    print(f"[{label}] {mail}")
