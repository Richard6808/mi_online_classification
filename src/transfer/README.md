# 迁移学习数据划分模块

本模块提供 BCI Competition IV 2a 的多受试者预处理数据加载与少样本迁移实验划分。

## 当前约定

- 只加载 `A??T_processed.npz`，即各受试者带标签的训练 session 预处理文件。
- 每个 NPZ 至少包含 `X`、`y`；可选包含 `sfreq`、`ch_names`。
- `X` 形状为 `(trials, channels, samples)`，也兼容 `(trials, 1, channels, samples)`。
- 标签编码：0 左手、1 右手、2 双脚、3 舌头。
- 目标受试者每类抽取 K 个 trial 作为 calibration/fine-tuning 数据。
- 目标受试者剩余 trial 作为 test；其他受试者的所有 trial 作为 source training。

## 使用示例

```python
from pathlib import Path
from src.data.multi_subject_dataset import load_all_subjects
from src.transfer.subject_split import make_transfer_fold

dataset = load_all_subjects(
    Path("data/processed"),
    expected_subjects=[f"A{i:02d}" for i in range(1, 10)],
)

fold = make_transfer_fold(
    dataset,
    target_subject="A01",
    shots_per_class=5,
    seed=42,
)

print("源域受试者:", fold.source_subjects)
print("源域训练样本:", len(fold.source_indices))
print("目标域校准样本:", len(fold.calibration_indices))
print("目标域测试样本:", len(fold.test_indices))
```

## 实验解释与限制

例如 5-shot/class 表示目标受试者每类 5 个标注 trial，共 20 个校准 trial。

如果当前使用的是 BCI IV 2a 的 T session，校准集和测试集是从同一 session 的 trial 中分层随机划分的。这是可复现的同 session 留出评估，不代表跨 session 泛化。官方 E session 的标签可用性与本地数据版本需要单独确认，不能默认把 E session 当作有真实标签的测试集。

本模块不执行归一化，也不拟合任何数据变换。后续训练时，归一化参数必须只从 source training 或允许使用的 calibration 数据中拟合，严禁使用 target test 估计均值、方差或其他预处理参数。
