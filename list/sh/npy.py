import numpy as np

# 假设你的特征文件路径
feature_path = "/home/VAD/list/sh/sh-gt.npy"

# 读取特征
features = np.load(feature_path)

# 打印形状
print("特征 shape:", features[19600:20304])
