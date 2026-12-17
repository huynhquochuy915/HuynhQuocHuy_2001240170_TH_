import numpy as np

SO_THANG = 3
KHO = 5
SX_TOI_DA = 4
nhu_cau = [1, 3, 5]
xac_suat = [0.3, 0.5, 0.2]
GIA_BAN, PHI_SX, PHI_CO_DINH, PHI_LUU = 10, 4, 3, 1
states = [(t, s) for t in range(SO_THANG) for s in range(KHO + 1)]


def hanh_dong(s):
    return range(min(SX_TOI_DA, KHO - s) + 1)


def q_value(t, s, a, V):
    q = -PHI_SX * a - (PHI_CO_DINH if a > 0 else 0)
    for d, p in zip(nhu_cau, xac_suat):
        ban = min(s + a, d)
        con = s + a - ban
        q += p * (GIA_BAN * ban - PHI_LUU * con + V.get((t + 1, con), 0))
    return q


policy = {st: 0 for st in states}
V = {st: 0.0 for st in states}
vong = 0
while True:
    vong += 1
    while True:
        delta = 0
        for t, s in states:
            moi = q_value(t, s, policy[(t, s)], V)
            delta = max(delta, abs(moi - V[(t, s)]))
            V[(t, s)] = moi
        if delta < 1e-8:
            break
    on_dinh = True
    for t, s in states:
        tot_nhat = max(hanh_dong(s), key=lambda a: q_value(t, s, a, V))
        if q_value(t, s, tot_nhat, V) > q_value(t, s, policy[(t, s)], V) + 1e-9:
            policy[(t, s)] = tot_nhat
            on_dinh = False
    if on_dinh:
        break

print(f"Policy Iteration hội tụ sau {vong} vòng")
for t in range(SO_THANG):
    print(f"\nTháng {t + 1}")
    for s in range(KHO + 1):
        print(f"  Tồn {s}: sản xuất {policy[(t, s)]} (lợi nhuận kỳ vọng {V[(t, s)]:.2f})")

rng = np.random.default_rng(42)
ket_qua = []
for lan in range(10000):
    ton, tong = 0, 0
    for t in range(SO_THANG):
        a = policy[(t, ton)]
        d = rng.choice(nhu_cau, p=xac_suat)
        ban = min(ton + a, d)
        con = ton + a - ban
        tong += GIA_BAN * ban - PHI_SX * a - PHI_LUU * con - (PHI_CO_DINH if a > 0 else 0)
        ton = int(con)
    ket_qua.append(tong)
print(f"\nĐánh giá 10000 lần mô phỏng: trung bình {np.mean(ket_qua):.2f}, lý thuyết {V[(0, 0)]:.2f}")
