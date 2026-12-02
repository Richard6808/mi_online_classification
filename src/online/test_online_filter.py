
import numpy as np
from pathlib import Path
import sys

# 将项目根目录加入模块搜索路径
PROJECT_ROOT = Path(
    r"E:\bci_codes\mi_online_classification"
)

sys.path.insert(0, str(PROJECT_ROOT))

from src.online.online_filter import CausalBandpassFilter

# 创建模拟 EEG 数据
rng = np.random.default_rng(42)

data = rng.normal(
    0,
    1e-5,
    size=(22, 5000)
)

# 方法一：一次性处理
filter_full = CausalBandpassFilter()
result_full = filter_full.process(data)

# 方法二：分块处理
filter_stream = CausalBandpassFilter()

result_stream = np.zeros_like(data)

chunk_size = 250

for start in range(0, data.shape[1], chunk_size):

    end = min(start + chunk_size, data.shape[1])

    result_stream[:, start:end] = (
        filter_stream.process(data[:, start:end])
    )

# 计算误差
error = np.abs(result_full - result_stream)

print("整段滤波:", result_full.shape)
print("分块滤波:", result_stream.shape)
print("最大误差:", np.max(error))
print("平均误差:", np.mean(error))

assert np.allclose(
    result_full,
    result_stream,
    atol=1e-12
)

print("\n在线滤波模块测试通过！")
