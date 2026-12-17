import numpy as np
import matplotlib.pyplot as plt

TRANG_THAI = ["Ít khách", "Khách vừa", "Đông khách"]
HANH_DONG = ["Thấp", "Trung bình", "Cao"]
CHI_PHI = [1, 3, 6]
DOANH_THU = [4, 10, 18]
P = np.array([
    [[0.80, 0.18, 0.02], [0.40, 0.50, 0.10], [0.20, 0.50, 0.30]],
    [[0.50, 0.45, 0.05], [0.15, 0.65, 0.20], [0.05, 0.45, 0.50]],
    [[0.20, 0.55, 0.25], [0.05, 0.35, 0.60], [0.02, 0.18, 0.80]],
])

rng = np.random.default_rng(42)
Q = np.zeros((3, 3))
dem = np.zeros((3, 3))
gamma = 0.9
epsilon = 1.0
lich_su = []

for episode in range(3000):
    s = rng.integers(3)
    tong = 0
    for ngay in range(30):
        a = rng.integers(3) if rng.random() < epsilon else int(np.argmax(Q[s]))
        s2 = rng.choice(3, p=P[s, a])
        r = DOANH_THU[s2] - CHI_PHI[a]
        dem[s, a] += 1
        alpha = 1 / dem[s, a] ** 0.6
        Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])
        s = s2
        tong += r
    lich_su.append(tong)
    epsilon = max(0.05, epsilon * 0.998)

print("Bảng Q:\n", Q.round(2))
for s, ten in enumerate(TRANG_THAI):
    print(f"{ten}: chọn quảng cáo {HANH_DONG[int(np.argmax(Q[s]))]}")

plt.plot(np.convolve(lich_su, np.ones(100) / 100, mode="valid"))
plt.xlabel("Episode")
plt.ylabel("Lợi nhuận 30 ngày")
plt.show()
