import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler

THU_MUC = "hinh_anh"
if not os.path.exists(THU_MUC):
    os.makedirs(THU_MUC)
    rng = np.random.default_rng(0)
    mau = {"do": (200, 40, 40), "xanh_la": (40, 180, 60), "xanh_duong": (40, 70, 200)}
    for ten, m in mau.items():
        for i in range(1, 6):
            anh = np.clip(np.array(m) + rng.normal(0, 25, (64, 64, 3)), 0, 255)
            Image.fromarray(anh.astype(np.uint8)).save(f"{THU_MUC}/{ten}_{i}.png")

ten_file = sorted(f for f in os.listdir(THU_MUC) if f.lower().endswith((".png", ".jpg", ".jpeg")))
dac_trung = []
for f in ten_file:
    a = np.array(Image.open(os.path.join(THU_MUC, f)).convert("RGB").resize((64, 64)), dtype=float)
    xam = a.mean(axis=2)
    do_net = np.abs(np.diff(xam, axis=0)).mean() + np.abs(np.diff(xam, axis=1)).mean()
    dac_trung.append([*a.mean(axis=(0, 1)), xam.mean(), xam.std(), do_net])

df = pd.DataFrame(dac_trung, index=ten_file, columns=["R", "G", "B", "DoSang", "TuongPhan", "DoNet"])
X = StandardScaler().fit_transform(df)
Z = linkage(X, method="ward")

plt.figure(figsize=(11, 6))
dendrogram(Z, labels=ten_file, leaf_rotation=90)
plt.title("Dendrogram hình ảnh")
plt.tight_layout()
plt.show()

df["Cum"] = fcluster(Z, t=3, criterion="maxclust")
df.to_csv("ket_qua_phan_cum_anh.csv", index_label="TenAnh")
print(df.round(1))
for cum, nhom in df.groupby("Cum"):
    print(f"Cụm {cum}: {', '.join(nhom.index)}")
