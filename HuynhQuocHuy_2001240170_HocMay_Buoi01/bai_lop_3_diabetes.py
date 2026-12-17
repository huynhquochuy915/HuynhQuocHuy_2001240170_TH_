import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = load_diabetes(as_frame=True)
df = data.frame
print(df.shape)
print(df.describe().round(3))
print("Giá trị thiếu:", df.isnull().sum().sum())
print(df.corr()["target"].sort_values(ascending=False).round(3))

X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

for ten, model in [("Linear", LinearRegression()), ("Ridge(alpha=1)", Ridge(alpha=1.0))]:
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    print(f"\n{ten}")
    print("MSE :", mean_squared_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("MAE :", mean_absolute_error(y_test, y_pred))
    print("R2  :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Giá trị thực")
plt.ylabel("Giá trị dự đoán")
plt.title("Dự đoán vs thực tế (bộ dữ liệu Diabetes)")
plt.show()
