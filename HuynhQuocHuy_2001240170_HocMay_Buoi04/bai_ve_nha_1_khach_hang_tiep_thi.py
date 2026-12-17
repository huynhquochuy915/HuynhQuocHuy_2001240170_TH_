import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(10)
rows = []
for so_lan, tien, loai in [(12, 150, "Thực phẩm"), (3, 2500, "Điện tử"), (6, 600, "Thời trang")]:
    for _ in range(20):
        rows.append([max(1, int(rng.normal(so_lan, 1.5))), int(rng.normal(tien, tien * 0.15)), loai])
df = pd.DataFrame(rows, columns=["SoLanMua", "ChiTieuTB_nghin", "LoaiYeuThich"])

so = StandardScaler().fit_transform(df[["SoLanMua", "ChiTieuTB_nghin"]])
loai = pd.get_dummies(df["LoaiYeuThich"]).to_numpy(dtype=float)
X = np.hstack([so, loai])
Z = linkage(X, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(Z)
plt.axhline(y=6, color="red", linestyle="--")
plt.title("Dendrogram khách hàng")
plt.ylabel("Khoảng cách")
plt.show()

df["Cum"] = fcluster(Z, t=3, criterion="maxclust")
bang = df.groupby("Cum").agg(
    SoKhach=("SoLanMua", "size"),
    SoLanMuaTB=("SoLanMua", "mean"),
    ChiTieuTB=("ChiTieuTB_nghin", "mean"),
    LoaiPhoBien=("LoaiYeuThich", lambda s: s.mode()[0]),
)
print(bang.round(1))

for cum, row in bang.iterrows():
    if row["SoLanMuaTB"] >= 9:
        y_tuong = "mua thường xuyên, nên tích điểm và tặng voucher"
    elif row["ChiTieuTB"] >= 1500:
        y_tuong = "giá trị đơn cao, nên chăm sóc VIP và trả góp"
    else:
        y_tuong = "mức trung bình, nên gợi ý combo và khuyến mãi theo mùa"
    print(f"Cụm {cum} ({row['LoaiPhoBien']}): {y_tuong}")

plt.scatter(df["SoLanMua"], df["ChiTieuTB_nghin"], c=df["Cum"], cmap="viridis")
plt.xlabel("Số lần mua/tháng")
plt.ylabel("Chi tiêu trung bình (nghìn)")
plt.title("Các nhóm khách hàng")
plt.show()
