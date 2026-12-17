import numpy as np
from sklearn.datasets import fetch_california_housing, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

# Phần 1: SVR với dữ liệu giá nhà
data = fetch_california_housing(as_frame=True)
df = data.frame.sample(n=min(len(data.frame), 3000), random_state=42)
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("SVR")
for kernel in ["linear", "rbf"]:
    model = SVR(kernel=kernel, C=1.0)
    model.fit(X_train_s, y_train)
    p = model.predict(X_test_s)
    print(f"kernel={kernel:6s}: MSE={mean_squared_error(y_test, p):.4f} R2={r2_score(y_test, p):.4f}")

# Phần 2: SVC với dữ liệu Iris
iris = load_iris()
Xi_train, Xi_test, yi_train, yi_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)
sc = StandardScaler()
Xi_train = sc.fit_transform(Xi_train)
Xi_test = sc.transform(Xi_test)

print("\nSVC (Iris)")
for kernel in ["linear", "rbf"]:
    model = SVC(kernel=kernel).fit(Xi_train, yi_train)
    print(f"kernel={kernel:6s}: accuracy={accuracy_score(yi_test, model.predict(Xi_test)):.4f}")
