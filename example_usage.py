#!/usr/bin/env python3
"""
MGNN 训练脚本使用示例
展示如何使用原子基准能量偏移功能
"""

import torch
from train_mgnn import AtomicReferenceEnergyManager, MGNNTrainer

def demo_energy_offset():
    """演示原子基准能量偏移功能"""
    
    # 示例配置
    energy_config = {
        'enabled': True,
        'energies': {
            1: -13.6,    # H
            6: -1029.0,  # C  
            7: -1485.0,  # N
            8: -2042.0,  # O
        },
        'default_energy': 0.0
    }
    
    # 创建能量管理器
    energy_manager = AtomicReferenceEnergyManager(energy_config)
    
    # 示例：水分子 H2O
    # 原子序数: [1, 1, 8] (H, H, O)
    atomic_numbers = torch.tensor([1, 1, 8], dtype=torch.long)
    
    # 假设原始总能量
    original_energy = torch.tensor(-2500.0)  # eV
    
    print("=== 原子基准能量偏移演示 ===")
    print(f"分子组成: H2O")
    print(f"原子序数: {atomic_numbers.tolist()}")
    print(f"原始总能量: {float(original_energy):.3f} eV")
    
    # 计算基准能量
    ref_energy = energy_manager.get_reference_energy(atomic_numbers)
    print(f"基准能量: {float(ref_energy):.3f} eV")
    print(f"  H: 2 × {energy_config['energies'][1]:.1f} = {2 * energy_config['energies'][1]:.1f} eV")
    print(f"  O: 1 × {energy_config['energies'][8]:.1f} = {energy_config['energies'][8]:.1f} eV")
    
    # 应用偏移
    offset_energy = energy_manager.apply_offset(original_energy, atomic_numbers)
    print(f"偏移后能量: {float(offset_energy):.3f} eV")
    
    # 验证反向偏移
    recovered_energy = energy_manager.reverse_offset(offset_energy, atomic_numbers)
    print(f"恢复原始能量: {float(recovered_energy):.3f} eV")
    print(f"误差: {float(torch.abs(recovered_energy - original_energy)):.6f} eV")

def run_training_example():
    """运行训练示例"""
    print("\n=== 训练示例 ===")
    print("请确保有以下文件:")
    print("1. config.yaml - 配置文件")
    print("2. water_data.xyz - 训练数据")
    print("3. MGNN.py - 模型定义文件")
    
    try:
        # 初始化训练器
        trainer = MGNNTrainer(config_path="config.yaml")
        print("✓ 训练器初始化成功")
        
        # 可以在这里开始训练
        # trainer.train()
        
    except FileNotFoundError as e:
        print(f"✗ 文件未找到: {e}")
        print("请确保所有必要文件存在")
    except Exception as e:
        print(f"✗ 初始化失败: {e}")

if __name__ == "__main__":
    # 演示能量偏移功能
    demo_energy_offset()
    
    # 运行训练示例（注释掉避免实际训练）
    run_training_example()