import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

rng = np.random.default_rng(42)
rows = []
for tuoi, chi in [(22, 3), (30, 15), (45, 8), (58, 4)]:
    for _ in range(50):
        rows.append([int(rng.normal(tuoi, 3)), round(rng.normal(chi, 1.2), 1)])
df = pd.DataFrame(rows, columns=["Tuoi", "ChiTieu_trieu"])

scaler = StandardScaler()
X = scaler.fit_transform(df)

ks = range(2, 11)
sse, sil = [], []
for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sse.append(model.inertia_)
    sil.append(silhouette_score(X, model.labels_))
    print(f"k={k}: SSE={model.inertia_:.2f}, silhouette={sil[-1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ks, sse, marker="o")
ax[0].set_title("Elbow")
ax[0].set_xlabel("K")
ax[0].set_ylabel("SSE")
ax[1].plot(ks, sil, marker="o")
ax[1].set_title("Silhouette")
ax[1].set_xlabel("K")
plt.show()

model = KMeans(n_clusters=4, n_init=10, random_state=42)
df["Cum"] = model.fit_predict(X)
print(df.groupby("Cum").mean().round(1))

tam = scaler.inverse_transform(model.cluster_centers_)
plt.scatter(df["Tuoi"], df["ChiTieu_trieu"], c=df["Cum"], cmap="viridis")
plt.scatter(tam[:, 0], tam[:, 1], c="red", marker="X", s=200)
plt.xlabel("Tuổi")
plt.ylabel("Chi tiêu (triệu)")
plt.title("Phân cụm khách hàng theo tuổi và chi tiêu")
plt.show()
