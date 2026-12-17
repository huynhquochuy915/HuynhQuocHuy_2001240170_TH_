import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

np.random.seed(42)
age = np.random.randint(25, 60, size=20)
salary = np.random.randint(50000, 150000, size=20)
data = pd.DataFrame({'Age': age, 'Salary': salary})
print(data.head())

plt.scatter(data['Age'], data['Salary'], color='blue', marker='o', s=50)
plt.title("Dữ liệu mẫu - Tuổi và Lương")
plt.xlabel("Tuổi")
plt.ylabel("Lương")
plt.show()

Z = linkage(data, method='ward')

plt.figure(figsize=(10, 7))
dendrogram(Z, labels=data.index.tolist())
plt.title("Dendrogram của phân cụm phân cấp")
plt.xlabel("Mẫu")
plt.ylabel("Khoảng cách")
plt.show()

max_distance = 70000
data['Cluster'] = fcluster(Z, max_distance, criterion='distance')
print(data)

plt.scatter(data['Age'], data['Salary'], c=data['Cluster'], cmap='prism', marker='o', s=50)
plt.title("Kết quả phân cụm phân cấp dựa trên Tuổi và Lương")
plt.xlabel("Tuổi")
plt.ylabel("Lương")
plt.show()
