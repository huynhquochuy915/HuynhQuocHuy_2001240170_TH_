import numpy as np

rng = np.random.default_rng(42)

N = 5
DICH = (4, 4)
VAT_CAN = {(1, 1), (1, 3), (2, 3), (3, 1)}
HUONG = [(-1, 0), (1, 0), (0, -1), (0, 1)]
KY_HIEU = ["↑", "↓", "←", "→"]
TRUOT = 0.1

Q = np.zeros((N, N, 4))
dem = np.zeros((N, N, 4))
for episode in range(30000):
    s = (0, 0) if episode % 2 == 0 else (int(rng.integers(N)), int(rng.integers(N)))
    for buoc in range(100):
        if s == DICH:
            break
        a = int(rng.integers(4)) if rng.random() < 0.2 else int(np.argmax(Q[s]))
        huong = a if rng.random() >= TRUOT else int(rng.integers(4))
        x, y = s[0] + HUONG[huong][0], s[1] + HUONG[huong][1]
        s2 = (x, y) if 0 <= x < N and 0 <= y < N else s
        r = 10 if s2 == DICH else -10 if s2 in VAT_CAN else -1
        dem[s][a] += 1
        alpha = 1 / dem[s][a] ** 0.6
        Q[s][a] += alpha * (r + 0.95 * Q[s2].max() - Q[s][a])
        s = s2

print("Bài 1 - Mê cung")
for i in range(N):
    print(" ".join("G" if (i, j) == DICH else "X" if (i, j) in VAT_CAN else KY_HIEU[int(np.argmax(Q[i, j]))] for j in range(N)))

SO_THANG, KHO, SX_TOI_DA = 3, 5, 4
nhu_cau = [1, 3, 5]
xac_suat = [0.3, 0.5, 0.2]
GIA_BAN, PHI_SX, PHI_CO_DINH, PHI_LUU = 10, 4, 3, 1

Q2 = np.full((SO_THANG + 1, KHO + 1, SX_TOI_DA + 1), -np.inf)
for s in range(KHO + 1):
    Q2[:, s, :min(SX_TOI_DA, KHO - s) + 1] = 0
dem2 = np.zeros_like(Q2)

for episode in range(150000):
    s = int(rng.integers(KHO + 1))
    for t in range(SO_THANG):
        so_hd = min(SX_TOI_DA, KHO - s) + 1
        a = int(rng.integers(so_hd)) if rng.random() < 0.3 else int(np.argmax(Q2[t, s]))
        d = nhu_cau[int(np.searchsorted(np.cumsum(xac_suat), rng.random()))]
        ban = min(s + a, d)
        con = s + a - ban
        r = GIA_BAN * ban - PHI_SX * a - PHI_LUU * con - (PHI_CO_DINH if a > 0 else 0)
        dem2[t, s, a] += 1
        alpha = 1 / dem2[t, s, a] ** 0.7
        Q2[t, s, a] += alpha * (r + Q2[t + 1, con].max() - Q2[t, s, a])
        s = con

print("\nBài 2 - Kế hoạch sản xuất")
for t in range(SO_THANG):
    print(f"Tháng {t + 1}:", ", ".join(f"tồn {s} -> sx {int(np.argmax(Q2[t, s]))}" for s in range(KHO + 1)))
