import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# load_boston đã bị xóa khỏi sklearn từ bản 1.2 nên dùng California Housing
data = fetch_california_housing(as_frame=True)
df = data.frame
print(df.shape)
print(df.head())
print("Giá trị thiếu:", df.isnull().sum().sum())

X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Intercept:", model.intercept_)
print(pd.Series(model.coef_, index=X.columns).round(4))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Giá thực")
plt.ylabel("Giá dự đoán")
plt.title("California Housing - Linear Regression")
plt.show()
