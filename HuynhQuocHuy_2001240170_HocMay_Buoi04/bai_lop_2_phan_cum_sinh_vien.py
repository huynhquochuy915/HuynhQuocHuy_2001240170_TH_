import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

rng = np.random.default_rng(1)
rows = []
for diem in [(8.5, 8.5, 8.0, 8.0), (6.5, 6.5, 6.5, 6.5), (4.0, 4.5, 4.5, 5.0)]:
    for _ in range(10):
        rows.append(np.clip(rng.normal(diem, 0.5), 0, 10).round(1))
df = pd.DataFrame(rows, columns=["Toan", "Ly", "Hoa", "Sinh"])
df.index = [f"SV{i:02d}" for i in range(1, len(df) + 1)]

Z = linkage(df, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(Z, labels=df.index.tolist())
plt.axhline(y=5, color="red", linestyle="--")
plt.title("Dendrogram sinh viên")
plt.ylabel("Khoảng cách")
plt.show()

df["Cum"] = fcluster(Z, t=3, criterion="maxclust")
tb = df.groupby("Cum").mean()
print(tb.round(2))
for cum, nhom in df.groupby("Cum"):
    print(f"Cụm {cum} (điểm TB {tb.loc[cum].mean():.2f}): {', '.join(nhom.index)}")

tb.plot(kind="bar", figsize=(9, 5))
plt.title("Điểm trung bình từng môn theo cụm")
plt.ylabel("Điểm")
plt.show()
