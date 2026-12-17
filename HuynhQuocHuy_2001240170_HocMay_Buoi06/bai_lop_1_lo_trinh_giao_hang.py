import random

DUONG = {
    "Kho": {"A": (4, 0.1), "B": (2, 0.6)},
    "A": {"C": (5, 0.2), "D": (7, 0.1)},
    "B": {"A": (1, 0.2), "C": (8, 0.3), "D": (10, 0.1)},
    "C": {"D": (2, 0.5), "Dich": (6, 0.2)},
    "D": {"Dich": (3, 0.3)},
    "Dich": {},
}
PHI_TAC = 3
NGAN_SACH = 30
gamma = 1.0


def q_value(s, a, V):
    chi_phi, p_tac = DUONG[s][a]
    return p_tac * (-PHI_TAC + gamma * V[s]) + (1 - p_tac) * (-chi_phi + gamma * V[a])


V = {s: 0.0 for s in DUONG}
while True:
    delta = 0
    for s in DUONG:
        if not DUONG[s]:
            continue
        moi = max(q_value(s, a, V) for a in DUONG[s])
        delta = max(delta, abs(moi - V[s]))
        V[s] = moi
    if delta < 1e-6:
        break

policy = {s: max(DUONG[s], key=lambda a: q_value(s, a, V)) for s in DUONG if DUONG[s]}

for s, a in policy.items():
    print(f"Tại {s}: đi đến {a} (chi phí kỳ vọng còn lại {-V[s]:.2f})")

random.seed(42)
s, tong, lo_trinh = "Kho", 0, ["Kho"]
while DUONG[s]:
    a = policy[s]
    chi_phi, p_tac = DUONG[s][a]
    if random.random() < p_tac:
        tong += PHI_TAC
        print(f"{s} -> {a}: tắc đường, phải chờ")
    else:
        tong += chi_phi
        print(f"{s} -> {a}: thông thoáng")
        s = a
        lo_trinh.append(s)

print("Lộ trình:", " -> ".join(lo_trinh))
print(f"Chi phí: {tong}, tiết kiệm: {NGAN_SACH - tong} so với ngân sách {NGAN_SACH}")
print(f"Tiết kiệm kỳ vọng: {NGAN_SACH + V['Kho']:.2f}")
