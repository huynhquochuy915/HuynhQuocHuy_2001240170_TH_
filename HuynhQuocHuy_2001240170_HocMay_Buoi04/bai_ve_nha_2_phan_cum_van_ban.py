import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "Đội tuyển bóng đá thắng trận chung kết với hai bàn thắng",
    "Cầu thủ ghi bàn giúp đội bóng đá vô địch giải đấu",
    "Huấn luyện viên đội tuyển công bố danh sách cầu thủ dự giải",
    "Trận bóng đá tối nay thu hút hàng nghìn cổ động viên",
    "Ngân hàng giảm lãi suất cho vay để hỗ trợ doanh nghiệp",
    "Lãi suất tiết kiệm tại nhiều ngân hàng tăng trong tháng này",
    "Doanh nghiệp vay vốn ngân hàng để mở rộng sản xuất",
    "Thị trường chứng khoán tăng mạnh nhờ cổ phiếu ngân hàng",
    "Bác sĩ khuyên người dân tiêm vắc xin phòng bệnh cúm",
    "Bệnh viện tiếp nhận nhiều bệnh nhân mắc bệnh sốt xuất huyết",
    "Người dân nên khám sức khỏe định kỳ để phát hiện bệnh sớm",
    "Bác sĩ bệnh viện cảnh báo bệnh cúm tăng khi giao mùa",
]
stop = ["với", "để", "cho", "tại", "trong", "này", "nhờ", "khi", "nên", "hai", "nhiều"]

vec = TfidfVectorizer(stop_words=stop)
X = vec.fit_transform(docs).toarray()
Z = linkage(X, method="average", metric="cosine")

plt.figure(figsize=(10, 6))
dendrogram(Z, labels=[f"VB{i}" for i in range(1, len(docs) + 1)])
plt.title("Dendrogram văn bản")
plt.ylabel("Khoảng cách cosine")
plt.show()

labels = fcluster(Z, t=3, criterion="maxclust")
words = vec.get_feature_names_out()
for cum in sorted(set(labels)):
    top = X[labels == cum].mean(axis=0).argsort()[::-1][:5]
    print(f"\nCụm {cum} - từ khóa: {', '.join(words[top])}")
    for i, doc in enumerate(docs):
        if labels[i] == cum:
            print(f"  VB{i + 1}: {doc}")
