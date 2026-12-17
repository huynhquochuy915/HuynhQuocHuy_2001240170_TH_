import numpy as np

N = 5
DICH = (4, 4)
VAT_CAN = {(1, 1), (1, 3), (2, 3), (3, 1)}
HUONG = [(-1, 0), (1, 0), (0, -1), (0, 1)]
KY_HIEU = ["↑", "↓", "←", "→"]
TRUOT = 0.1
gamma = 0.95
states = [(i, j) for i in range(N) for j in range(N)]


def di(s, a):
    x, y = s[0] + HUONG[a][0], s[1] + HUONG[a][1]
    return (x, y) if 0 <= x < N and 0 <= y < N else s


def chuyen(s, a):
    ket_qua = [(1 - TRUOT, di(s, a))]
    ket_qua += [(TRUOT / 4, di(s, k)) for k in range(4)]
    return ket_qua


def thuong(s2):
    if s2 == DICH:
        return 10
    return -10 if s2 in VAT_CAN else -1


def q_value(s, a, V):
    return sum(p * (thuong(s2) + gamma * V[s2]) for p, s2 in chuyen(s, a))


V = {s: 0.0 for s in states}
while True:
    delta = 0
    for s in states:
        if s == DICH:
            continue
        moi = max(q_value(s, a, V) for a in range(4))
        delta = max(delta, abs(moi - V[s]))
        V[s] = moi
    if delta < 1e-6:
        break

policy = {s: max(range(4), key=lambda a: q_value(s, a, V)) for s in states if s != DICH}

print("Chính sách (X: vật cản, G: đích)")
for i in range(N):
    print(" ".join("G" if (i, j) == DICH else "X" if (i, j) in VAT_CAN else KY_HIEU[policy[(i, j)]] for j in range(N)))

rng = np.random.default_rng(42)
s, duong_di, tong = (0, 0), [(0, 0)], 0
while s != DICH and len(duong_di) < 100:
    ds = chuyen(s, policy[s])
    s = ds[rng.choice(len(ds), p=[p for p, _ in ds])][1]
    tong += thuong(s)
    duong_di.append(s)
print("\nĐường đi mô phỏng:", duong_di)
print("Tổng phần thưởng:", tong)
