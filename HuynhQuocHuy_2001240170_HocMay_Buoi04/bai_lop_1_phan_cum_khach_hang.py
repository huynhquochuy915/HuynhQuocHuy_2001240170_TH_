import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
nhom = [(25, 200, 550), (40, 600, 700), (55, 350, 800)]
rows = []
for tuoi, thu_nhap, tin_dung in nhom:
    for _ in range(15):
        rows.append([int(rng.normal(tuoi, 3)), int(rng.normal(thu_nhap, 40)), int(rng.normal(tin_dung, 25))])
df = pd.DataFrame(rows, columns=["Tuoi", "ThuNhapNam_trieu", "DiemTinDung"])
df.to_csv("khach_hang.csv", index=False)
df = pd.read_csv("khach_hang.csv")

X = StandardScaler().fit_transform(df)
Z = linkage(X, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(Z)
plt.axhline(y=5, color="red", linestyle="--")
plt.title("Dendrogram khách hàng")
plt.xlabel("Khách hàng")
plt.ylabel("Khoảng cách")
plt.show()

df["Cum"] = fcluster(Z, t=3, criterion="maxclust")
print(df.groupby("Cum").mean().round(1))
print(df["Cum"].value_counts())

fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")
ax.scatter(df["Tuoi"], df["ThuNhapNam_trieu"], df["DiemTinDung"], c=df["Cum"], cmap="viridis", s=40)
ax.set_xlabel("Tuổi")
ax.set_ylabel("Thu nhập năm (triệu)")
ax.set_zlabel("Điểm tín dụng")
plt.title("Kết quả phân cụm khách hàng")
plt.show()
