# MGNN 训练脚本 - 支持原子基准能量偏移

这是一个重构的 MGNN（Message Passing Graph Neural Network）训练脚本，新增了原子基准能量偏移功能，提高训练的数值稳定性。

## 新增功能

### 原子基准能量偏移

原子基准能量偏移通过减去各原子的参考能量来预处理总能量，使目标能量更接近零，提高训练稳定性：

```
E_offset = E_total - Σ E_ref(Z_i)
```

其中：
- `E_total`: 原始总能量
- `E_ref(Z_i)`: 原子序数为 Z_i 的原子的基准能量
- `E_offset`: 偏移后的能量

## 配置文件

在 `config.yaml` 中添加原子基准能量配置：

```yaml
# 原子基准能量配置 (eV)
atomic_reference_energies:
  enabled: true
  # 常见元素的基准能量
  energies:
    1: -13.6    # H  氢
    6: -1029.0  # C  碳
    7: -1485.0  # N  氮  
    8: -2042.0  # O  氧
    16: -3977.0 # S  硫
    17: -4601.0 # Cl 氯
  # 默认能量（未配置的原子类型）
  default_energy: 0.0
```

## 使用方法

### 1. 基本训练

```python
from train_mgnn import MGNNTrainer

# 初始化训练器
trainer = MGNNTrainer(config_path="config.yaml")

# 开始训练
trainer.train()
```

### 2. 能量偏移演示

```python
from train_mgnn import AtomicReferenceEnergyManager
import torch

# 创建能量管理器
energy_config = {
    'enabled': True,
    'energies': {1: -13.6, 8: -2042.0},
    'default_energy': 0.0
}
energy_manager = AtomicReferenceEnergyManager(energy_config)

# 示例：水分子 H2O
atomic_numbers = torch.tensor([1, 1, 8])  # H, H, O
original_energy = torch.tensor(-2500.0)   # eV

# 应用偏移
offset_energy = energy_manager.apply_offset(original_energy, atomic_numbers)
print(f"偏移后能量: {float(offset_energy):.3f} eV")
```

## 主要组件

### AtomicReferenceEnergyManager
- 管理原子基准能量配置
- 提供能量偏移和反向偏移功能
- 支持动态配置不同原子类型的基准能量

### WaterDataset
- 在数据加载时自动应用能量偏移
- 保持原有的数据格式和兼容性
- 提供偏移效果的分析和日志

### MGNNTrainer
- 集成能量偏移功能
- 保持原有的训练流程和损失函数
- 在检查点中保存能量偏移配置

## 文件结构

```
.
├── train_mgnn.py      # 主训练脚本
├── config.yaml        # 配置文件
├── example_usage.py   # 使用示例
├── README.md          # 说明文档
└── MGNN.py           # MGNN 模型定义（需要提供）
```

## 运行示例

1. 准备数据文件 `water_data.xyz`
2. 确保有 `MGNN.py` 模型定义文件
3. 运行演示：
   ```bash
   python example_usage.py
   ```
4. 开始训练：
   ```bash
   python train_mgnn.py
   ```

## 主要改进

1. **数值稳定性**: 通过能量偏移减小目标值范围
2. **配置灵活性**: 支持不同原子类型的基准能量配置
3. **向后兼容**: 可以禁用偏移功能保持原有行为
4. **完整性**: 在模型保存和加载时保持偏移配置
5. **透明性**: 提供详细的日志和验证信息

## 注意事项

- 基准能量值需要根据具体的计算方法和基组选择
- 建议在同一数据集上保持一致的基准能量配置
- 模型预测时需要使用相同的偏移配置进行反向转换