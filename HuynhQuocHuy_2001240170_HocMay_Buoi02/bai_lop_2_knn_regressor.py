import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Boston Housing đã bị xóa khỏi sklearn nên dùng California Housing
data = fetch_california_housing(as_frame=True)
df = data.frame.sample(n=min(len(data.frame), 3000), random_state=42)
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("Không chuẩn hóa:")
for k in [3, 5, 7, 9]:
    m = KNeighborsRegressor(n_neighbors=k).fit(X_train, y_train)
    p = m.predict(X_test)
    print(f"k={k}: MSE={mean_squared_error(y_test, p):.4f} R2={r2_score(y_test, p):.4f}")

print("\nCó chuẩn hóa:")
for k in [3, 5, 7, 9]:
    m = KNeighborsRegressor(n_neighbors=k).fit(X_train_s, y_train)
    p = m.predict(X_test_s)
    print(f"k={k}: MSE={mean_squared_error(y_test, p):.4f} R2={r2_score(y_test, p):.4f}")
