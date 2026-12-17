import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42)

model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, 'decision_tree_model.pkl')

loaded_model = joblib.load('decision_tree_model.pkl')
y_pred = loaded_model.predict(X_test)
print("Kết quả dự đoán:", y_pred)

mau_moi = [[5.1, 3.5, 1.4, 0.2]]
print("Mẫu mới thuộc loài:", data.target_names[loaded_model.predict(mau_moi)[0]])
