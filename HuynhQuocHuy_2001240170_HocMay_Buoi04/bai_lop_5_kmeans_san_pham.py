import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

rng = np.random.default_rng(7)
rows = []
for diem in [(4.5, 4.0, 4.2, 4.4), (2.2, 1.8, 3.5, 2.3), (3.2, 4.5, 3.0, 2.8)]:
    for _ in range(20):
        rows.append(np.clip(rng.normal(diem, 0.3), 1, 5).round(1))
cot = ["ChatLuong", "GiaCa", "MauMa", "DoBen"]
df = pd.DataFrame(rows, columns=cot)
df.index = [f"SP{i:02d}" for i in range(1, len(df) + 1)]
print("Điểm GiaCa càng cao nghĩa là khách càng hài lòng về giá (giá hợp lý).")

X = df[cot]
ks = range(1, 9)
sse = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
plt.plot(ks, sse, marker="o")
plt.xlabel("K")
plt.ylabel("SSE")
plt.title("Elbow")
plt.show()

df["Cum"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)
tb = df.groupby("Cum")[cot].mean()
print(tb.round(2))

ten = {"ChatLuong": "chất lượng", "GiaCa": "giá cả", "MauMa": "mẫu mã", "DoBen": "độ bền"}
de_xuat = {"ChatLuong": "kiểm soát chất lượng, đổi nguyên liệu", "GiaCa": "điều chỉnh giá hoặc thêm khuyến mãi",
           "MauMa": "thiết kế lại mẫu mã", "DoBen": "tăng độ bền, mở rộng bảo hành"}
for cum, row in tb.iterrows():
    print(f"\nCụm {cum}: {', '.join(df[df['Cum'] == cum].index)}")
    tot = [ten[c] for c in cot if row[c] >= 3.8]
    yeu = [c for c in cot if row[c] < 3.2]
    print("  Điểm mạnh:", ", ".join(tot) or "không có")
    print("  Điểm yếu:", ", ".join(ten[c] for c in yeu) or "không có")
    if row["GiaCa"] < 3 and row["ChatLuong"] < 3:
        print("  Nhận xét: giá cao nhưng chất lượng kém")
    elif row["ChatLuong"] >= 4:
        print("  Nhận xét: chất lượng tốt")
    else:
        print("  Nhận xét: giá hợp lý, chất lượng trung bình")
    print("  Đề xuất:", "; ".join(de_xuat[c] for c in yeu) or "giữ chất lượng, đẩy mạnh quảng bá")

toa_do = PCA(n_components=2).fit_transform(X)
plt.scatter(toa_do[:, 0], toa_do[:, 1], c=df["Cum"], cmap="viridis")
plt.title("Các cụm sản phẩm (PCA)")
plt.show()
