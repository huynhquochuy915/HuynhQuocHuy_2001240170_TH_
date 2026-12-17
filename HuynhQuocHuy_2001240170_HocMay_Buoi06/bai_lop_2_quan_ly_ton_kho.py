import numpy as np

SUC_CHUA = 10
states = range(SUC_CHUA + 1)
nhu_cau = np.arange(7)
xac_suat = np.array([0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05])
GIA_BAN, GIA_NHAP, PHI_LUU, PHI_DAT = 10, 6, 1, 4
gamma = 0.9


def hanh_dong(s):
    return range(SUC_CHUA - s + 1)


def q_value(s, a, V):
    co = s + a
    q = -GIA_NHAP * a - (PHI_DAT if a > 0 else 0)
    for d, p in zip(nhu_cau, xac_suat):
        ban = min(co, d)
        con = co - ban
        q += p * (GIA_BAN * ban - PHI_LUU * con + gamma * V[con])
    return q


V = np.zeros(SUC_CHUA + 1)
while True:
    moi = np.array([max(q_value(s, a, V) for a in hanh_dong(s)) for s in states])
    delta = np.max(np.abs(moi - V))
    V = moi
    if delta < 1e-6:
        break

policy = [max(hanh_dong(s), key=lambda a: q_value(s, a, V)) for s in states]
for s in states:
    print(f"Tồn kho {s:2d}: đặt {policy[s]:2d} (V = {V[s]:.2f})")

rng = np.random.default_rng(42)
ton, tong = 0, 0
print("\nMô phỏng 12 tuần:")
for tuan in range(1, 13):
    a = policy[ton]
    d = rng.choice(nhu_cau, p=xac_suat)
    ban = min(ton + a, d)
    con = ton + a - ban
    loi = GIA_BAN * ban - GIA_NHAP * a - PHI_LUU * con - (PHI_DAT if a > 0 else 0)
    tong += loi
    print(f"Tuần {tuan:2d}: đầu {ton}, đặt {a}, nhu cầu {d}, bán {ban}, còn {con}, lợi nhuận {loi}")
    ton = con
print("Tổng lợi nhuận:", tong)
