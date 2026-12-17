import numpy as np

rng = np.random.default_rng(42)

DUONG = {
    "Kho": {"A": (4, 0.1), "B": (2, 0.6)},
    "A": {"C": (5, 0.2), "D": (7, 0.1)},
    "B": {"A": (1, 0.2), "C": (8, 0.3), "D": (10, 0.1)},
    "C": {"D": (2, 0.5), "Dich": (6, 0.2)},
    "D": {"Dich": (3, 0.3)},
    "Dich": {},
}
PHI_TAC = 3

Q = {s: {a: 0.0 for a in DUONG[s]} for s in DUONG}
dem = {s: {a: 0 for a in DUONG[s]} for s in DUONG}
for episode in range(30000):
    s = "Kho"
    while DUONG[s]:
        ds = list(DUONG[s])
        a = ds[rng.integers(len(ds))] if rng.random() < 0.2 else max(Q[s], key=Q[s].get)
        chi_phi, p_tac = DUONG[s][a]
        if rng.random() < p_tac:
            s2, r = s, -PHI_TAC
        else:
            s2, r = a, -chi_phi
        dem[s][a] += 1
        alpha = 1 / dem[s][a] ** 0.7
        tuong_lai = max(Q[s2].values()) if Q[s2] else 0
        Q[s][a] += alpha * (r + tuong_lai - Q[s][a])
        s = s2

print("Bài 1 - Lộ trình giao hàng")
s, lo_trinh = "Kho", ["Kho"]
while DUONG[s]:
    s = max(Q[s], key=Q[s].get)
    lo_trinh.append(s)
print(" -> ".join(lo_trinh), f"| chi phí kỳ vọng {-max(Q['Kho'].values()):.2f}")

SUC_CHUA = 10
nhu_cau = np.arange(7)
xac_suat = [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05]
GIA_BAN, GIA_NHAP, PHI_LUU, PHI_DAT = 10, 6, 1, 4
gamma = 0.9

Q2 = np.full((SUC_CHUA + 1, SUC_CHUA + 1), -np.inf)
for s in range(SUC_CHUA + 1):
    Q2[s, :SUC_CHUA - s + 1] = 0
dem2 = np.zeros_like(Q2)

so_buoc = 600000
ds_nhu_cau = rng.choice(nhu_cau, size=so_buoc, p=xac_suat)
ngau_nhien = rng.random(so_buoc)
s = 0
for t in range(so_buoc):
    if t % 50 == 0:
        s = int(rng.integers(SUC_CHUA + 1))
    if ngau_nhien[t] < 0.3:
        a = int(rng.integers(SUC_CHUA - s + 1))
    else:
        a = int(np.argmax(Q2[s]))
    co = s + a
    ban = min(co, ds_nhu_cau[t])
    con = co - ban
    r = GIA_BAN * ban - GIA_NHAP * a - PHI_LUU * con - (PHI_DAT if a > 0 else 0)
    dem2[s, a] += 1
    alpha = 1 / dem2[s, a] ** 0.7
    Q2[s, a] += alpha * (r + gamma * Q2[con].max() - Q2[s, a])
    s = int(con)

print("\nBài 2 - Tồn kho")
for s in range(SUC_CHUA + 1):
    print(f"Tồn kho {s:2d}: đặt {int(np.argmax(Q2[s]))}")
