import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler

data = {
    "ThanhPho": ["TP A", "TP B", "TP C", "TP D", "TP E", "TP F", "TP G", "TP H", "TP I", "TP J", "TP K", "TP L"],
    "GDP_dau_nguoi": [7200, 6800, 7500, 4200, 4500, 3900, 4300, 2100, 2400, 1900, 2200, 7000],
    "MucSong": [85, 82, 88, 68, 70, 65, 69, 48, 52, 45, 50, 84],
    "TyLeThatNghiep": [2.1, 2.4, 1.9, 3.5, 3.2, 3.8, 3.4, 5.6, 5.1, 6.0, 5.4, 2.3],
    "GiaoDuc": [90, 87, 92, 72, 75, 70, 74, 52, 55, 50, 54, 88],
}
df = pd.DataFrame(data).set_index("ThanhPho")

X = StandardScaler().fit_transform(df)
Z = linkage(X, method="ward")

plt.figure(figsize=(10, 6))
dendrogram(Z, labels=df.index.tolist())
plt.axhline(y=3, color="red", linestyle="--")
plt.title("Dendrogram các thành phố")
plt.ylabel("Khoảng cách")
plt.show()

df["Cum"] = fcluster(Z, t=3, criterion="maxclust")
print(df.groupby("Cum").mean().round(2))
for cum, nhom in df.groupby("Cum"):
    print(f"Cụm {cum}: {', '.join(nhom.index)}")
