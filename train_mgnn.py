#!/usr/bin/env python3
"""
MGNN 模型训练脚本（重构版，兼容 PyG Batch）
基于 config.yaml 配置文件训练 MGNN 模型
保留原 TRAIN.py 的能量归一化和损失函数
新增功能：原子基准能量偏移
"""

import os
import sys
import time
import yaml
import traceback
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 使用 PyG 的 DataLoader 类来继承并修正 collate 行为
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.data import Data, Batch

# 添加当前目录到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from MGNN import MGNN
from ase.io import read
from torch.utils.data import Dataset, random_split

# ----------------------------
# helper
# ----------------------------
def delattr_safe(obj, name):
    """删除属性但不抛异常（Data.clone() 的对象可删除）"""
    try:
        delattr(obj, name)
    except Exception:
        try:
            if hasattr(obj, "keys") and name in obj.keys():
                obj.__delitem__(name)
        except Exception:
            pass

# ----------------------------
# 原子基准能量管理器
# ----------------------------
class AtomicReferenceEnergyManager:
    """管理原子基准能量的类"""
    
    def __init__(self, config: Dict[str, Any]):
        self.enabled = config.get('enabled', False)
        self.reference_energies = config.get('energies', {})
        self.default_energy = config.get('default_energy', 0.0)
        
        # 转换键为整数（原子序数）
        self.reference_energies = {int(k): float(v) for k, v in self.reference_energies.items()}
        
        if self.enabled:
            print("原子基准能量偏移已启用:")
            for z, energy in sorted(self.reference_energies.items()):
                print(f"  Z={z}: {energy:.3f} eV")
            print(f"  默认能量: {self.default_energy:.3f} eV")
        else:
            print("原子基准能量偏移已禁用")
    
    def get_reference_energy(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """
        计算给定原子序数组合的总基准能量
        
        Args:
            atomic_numbers: [N] 原子序数张量
            
        Returns:
            total_ref_energy: 标量张量，总基准能量
        """
        if not self.enabled:
            return torch.tensor(0.0, device=atomic_numbers.device, dtype=torch.float32)
        
        total_ref_energy = torch.tensor(0.0, device=atomic_numbers.device, dtype=torch.float32)
        
        for z in atomic_numbers:
            z_int = int(z.item())
            ref_energy = self.reference_energies.get(z_int, self.default_energy)
            total_ref_energy += ref_energy
            
        return total_ref_energy
    
    def apply_offset(self, energy: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """
        对能量应用原子基准能量偏移
        
        Args:
            energy: 原始总能量
            atomic_numbers: [N] 原子序数张量
            
        Returns:
            offset_energy: 偏移后的能量
        """
        if not self.enabled:
            return energy
            
        ref_energy = self.get_reference_energy(atomic_numbers)
        return energy - ref_energy
    
    def reverse_offset(self, offset_energy: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """
        反向偏移，从偏移后的能量恢复原始能量
        
        Args:
            offset_energy: 偏移后的能量
            atomic_numbers: [N] 原子序数张量
            
        Returns:
            original_energy: 原始总能量
        """
        if not self.enabled:
            return offset_energy
            
        ref_energy = self.get_reference_energy(atomic_numbers)
        return offset_energy + ref_energy

# ----------------------------
# 自定义 DataLoader（继承 PyG 的 DataLoader）
# 目的：保留 PyG batching 行为（Batch.from_data_list），
#       但修正 cell/pbc 在某些 PyG 版本下被当作节点属性而被展开的问题。
# ----------------------------
class MyDataLoader(PyGDataLoader):
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset, **kwargs)

    def collate_fn(self, batch_list):
        """
        batch_list: list of Data
        Strategy:
          1. 从每个 Data 提取并移除 graph-level 属性 cell/pbc（以免被当成 node 属性展开）
          2. 使用 PyG 默认合并逻辑 (super().collate_fn) 合并剩余内容 -> Batch
          3. 把之前保存的 cell/pbc 按结构堆叠回 Batch
          4. 如果所有样本都有 forces，则把 forces 合并回 Batch.forces（按原子拼接）
        """
        # collect graph-level attributes
        cells = []
        pbcs = []
        forces_list = []
        new_list = []

        for data in batch_list:
            # clone to avoid modifying original
            d = data.clone()

            # ----------------
            # cell
            # ----------------
            if hasattr(d, "cell") and d.cell is not None:
                cell = d.cell
                # Cases we handle:
                # - cell is [1,3,3] -> squeeze to [3,3]
                # - cell is [3,3] -> ok
                # - cell is flattened [9] -> view(3,3)
                # - cell is 1D length 9 -> view(3,3)
                if cell.dim() == 3 and cell.shape[0] == 1 and cell.shape[1:] == (3, 3):
                    cell = cell.squeeze(0)
                elif cell.dim() == 2 and cell.shape == (3, 3):
                    pass
                elif cell.dim() == 1 and cell.numel() == 9:
                    cell = cell.view(3, 3)
                else:
                    # fallback
                    cell = torch.eye(3, dtype=torch.float32)
                cells.append(cell.unsqueeze(0))  # [1,3,3]
                delattr_safe(d, "cell")
            else:
                # no cell -> use identity
                cells.append(torch.eye(3, dtype=torch.float32).unsqueeze(0))

            # ----------------
            # pbc
            # ----------------
            if hasattr(d, "pbc") and d.pbc is not None:
                pbc = d.pbc
                # Cases:
                # - pbc is [1,3] -> squeeze to [3]
                # - pbc is [3] -> ok
                # - pbc is scalar bool -> replicate
                if pbc.dim() == 2 and pbc.shape[0] == 1 and pbc.shape[1] == 3:
                    pbc = pbc.squeeze(0)
                elif pbc.dim() == 1 and pbc.numel() == 3:
                    pass
                elif pbc.dim() == 0:
                    pbc = torch.tensor([bool(pbc.item())] * 3)
                else:
                    pbc = torch.tensor([True, True, True], dtype=torch.bool)
                pbcs.append(pbc.to(torch.bool).unsqueeze(0))  # [1,3]
                delattr_safe(d, "pbc")
            else:
                pbcs.append(torch.tensor([True, True, True], dtype=torch.bool).unsqueeze(0))

            # forces (may be None)
            forces_list.append(getattr(data, "forces", None))

            new_list.append(d)

        # Use PyG default collate to merge remaining attributes (pos, atomic numbers, etc.)
        batch = super().collate_fn(new_list)

        # attach cell and pbc back as graph-level stacked tensors [B,3,3] and [B,3]
        try:
            batch.cell = torch.cat(cells, dim=0)
        except Exception:
            batch.cell = torch.stack([c.squeeze(0) for c in cells], dim=0)

        try:
            batch.pbc = torch.cat(pbcs, dim=0)
        except Exception:
            batch.pbc = torch.stack([p.squeeze(0) for p in pbcs], dim=0)

        # forces: if every example has forces, concatenate them along node dimension
        if all((f is not None) for f in forces_list):
            batch.forces = torch.cat([f for f in forces_list], dim=0)
        else:
            # if not all have forces, preserve None to indicate absence
            batch.forces = None

        return batch

# ----------------------------
# LossComputer（保留原逻辑）
# ----------------------------
class LossComputer(nn.Module):
    def __init__(self, energy_weight: float = 1.0, force_weight: float = 1.0,
                 normalize: bool = True, loss_type: str = "MSE", huber_delta: float = 1.0):
        """
        loss_type: 'MSE' / 'MAE' / 'Huber'
        huber_delta: delta for Huber loss
        """
        super().__init__()
        self.energy_weight = float(energy_weight)
        self.force_weight = float(force_weight)
        self.normalize = normalize
        self.loss_type = loss_type.upper()
        self.huber_delta = huber_delta
        self.register_buffer("energy_mean", torch.tensor(0.0))
        self.register_buffer("energy_std", torch.tensor(1.0))

        # select loss function
        if self.loss_type == "MSE":
            self.criterion = nn.MSELoss()
        elif self.loss_type == "MAE":
            self.criterion = nn.L1Loss()
        elif self.loss_type == "HUBER":
            self.criterion = nn.HuberLoss(delta=self.huber_delta)
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

    def set_normalization_from_per_atom(self, per_atom_energies: torch.Tensor):
        if self.normalize and per_atom_energies.numel() > 1:
            self.energy_mean = per_atom_energies.mean()
            self.energy_std = per_atom_energies.std()
            if float(self.energy_std) <= 1e-12:
                self.energy_std = torch.tensor(1.0, device=self.energy_std.device)
        else:
            self.energy_mean = torch.tensor(0.0, device=self.energy_mean.device)
            self.energy_std = torch.tensor(1.0, device=self.energy_std.device)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]):
        device = outputs["energy"].device
        pred_E = outputs["energy"].view(-1)
        tgt_E = targets["energy"].view(-1).to(device)
        natoms = targets["natoms"].view(-1).to(device)

        # per-atom energies
        pred_E_pa = pred_E / natoms
        tgt_E_pa = tgt_E / natoms

        # 标准化
        pred_E_n = (pred_E_pa - self.energy_mean.to(device)) / self.energy_std.to(device)
        tgt_E_n = (tgt_E_pa - self.energy_mean.to(device)) / self.energy_std.to(device)
        energy_loss = self.criterion(pred_E_n, tgt_E_n)

        # forces
        force_loss = torch.tensor(0.0, device=device)
        if "forces" in outputs and outputs["forces"] is not None and targets.get("forces") is not None:
            pred_F = outputs["forces"]
            tgt_F = targets["forces"].to(device)
            if pred_F.dim() == 3 and tgt_F.dim() == 3:
                force_loss = self.criterion(pred_F, tgt_F)
            else:
                pred_F_flat = pred_F.view(-1, 3)
                tgt_F_flat = tgt_F.view(-1, 3)
                force_loss = self.criterion(pred_F_flat, tgt_F_flat)

        total_loss = self.energy_weight * energy_loss + self.force_weight * force_loss
        mae_per_atom = torch.mean(torch.abs(pred_E_pa - tgt_E_pa))

        return total_loss, {
            "total_loss": float(total_loss.item()),
            "energy_loss": float(energy_loss.item()),
            "force_loss": float(force_loss.item()),
            "mae_per_atom": float(mae_per_atom.item())
        }


# ----------------------------
# Dataset
# ----------------------------
class WaterDataset(Dataset):
    """水分子数据集类 - 支持原子基准能量偏移"""

    def __init__(self, xyz_file: str, energy_manager: AtomicReferenceEnergyManager, max_frames: int = None):
        print(f"Loading dataset from {xyz_file}")
        self.frames = read(xyz_file, index=":")
        if max_frames is not None:
            self.frames = self.frames[:max_frames]
        print(f"Loaded {len(self.frames)} frames")
        
        self.energy_manager = energy_manager
        self.analyze_data()

    def analyze_data(self):
        if len(self.frames) == 0:
            return
        sample = self.frames[0]
        print(f"Sample atoms: {len(sample)}, cell shape: {sample.cell.array.shape}, pbc: {sample.pbc}")
        
        # 分析能量偏移效果
        if self.energy_manager.enabled:
            original_energy = sample.info.get("energy", 0.0)
            atomic_numbers = torch.tensor(sample.get_atomic_numbers(), dtype=torch.long)
            ref_energy = self.energy_manager.get_reference_energy(atomic_numbers)
            offset_energy = original_energy - float(ref_energy)
            
            print(f"能量偏移示例:")
            print(f"  原始能量: {original_energy:.6f} eV")
            print(f"  基准能量: {float(ref_energy):.6f} eV")
            print(f"  偏移后能量: {offset_energy:.6f} eV")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        atoms = self.frames[idx]

        pos = torch.tensor(atoms.get_positions(), dtype=torch.float32)
        z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)

        # cell: ensure [1,3,3] output
        cell_array = getattr(atoms, "cell", None)
        if cell_array is not None:
            cell_arr = getattr(cell_array, "array", None) if hasattr(cell_array, "array") else cell_array
        else:
            cell_arr = None

        if getattr(cell_arr, "shape", None) == (3, 3):
            cell = torch.tensor(cell_arr, dtype=torch.float32).unsqueeze(0)  # [1,3,3]
        else:
            print(f"Warning: Unexpected cell shape {getattr(cell_arr, 'shape', None)}, using identity matrix")
            cell = torch.eye(3, dtype=torch.float32).unsqueeze(0)  # [1,3,3]

        # pbc: ensure [1,3]
        pbc_array = getattr(atoms, "pbc", None)
        if hasattr(pbc_array, "__len__") and len(pbc_array) == 3:
            pbc = torch.tensor(pbc_array, dtype=torch.bool).unsqueeze(0)    # [1,3]
        else:
            print(f"Warning: Unexpected PBC format {pbc_array}, using [True, True, True]")
            pbc = torch.tensor([True, True, True], dtype=torch.bool).unsqueeze(0)  # [1,3]

        natoms = torch.tensor(len(atoms), dtype=torch.long)

        # energy - 应用原子基准能量偏移
        if "energy" in atoms.info:
            original_energy = float(atoms.info["energy"])
        else:
            try:
                original_energy = float(atoms.get_potential_energy())
            except Exception:
                original_energy = 0.0
        
        # 应用能量偏移
        energy_tensor = torch.tensor(original_energy, dtype=torch.float32)
        offset_energy = self.energy_manager.apply_offset(energy_tensor, z)
        energy = offset_energy

        # forces
        forces = None
        if "forces" in atoms.arrays:
            forces = torch.tensor(atoms.arrays["forces"], dtype=torch.float32)
        elif "force" in atoms.arrays:
            forces = torch.tensor(atoms.arrays["force"], dtype=torch.float32)
        else:
            try:
                f = atoms.get_forces()
                if f is not None:
                    forces = torch.tensor(f, dtype=torch.float32)
            except Exception:
                forces = None

        data = Data(
            pos=pos,
            atomic_numbers=z,
            cell=cell,        # [1,3,3]
            pbc=pbc,          # [1,3]
            energy=energy,    # [] (已应用偏移)
            natoms=natoms     # []
        )
        data.forces = forces
        return data

# ----------------------------
# Trainer
# ----------------------------
class MGNNTrainer:
    """MGNN 模型训练器（整合原 TRAIN.py 的损失函数）"""

    def __init__(self, config_path: str = "config.yaml", device: str = "auto"):
        self.config = self._load_config(config_path)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")

        # 初始化原子基准能量管理器
        self.energy_manager = AtomicReferenceEnergyManager(
            self.config.get('atomic_reference_energies', {})
        )

        self._setup_datasets()
        self._setup_dataloaders()
        self.validate_data_format()
        self._setup_components()

        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def _load_config(self, config_path: str) -> Dict:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件 {config_path} 未找到")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        required_sections = ['model', 'dataset', 'training', 'optimizer', 'loss', 'scheduler']
        for section in required_sections:
            if section not in config:
                raise KeyError(f"配置文件缺少必要字段: {section}")

        if 'normalization' not in config:
            config['normalization'] = {'apply': True, 'mean': None, 'std': None}
        if 'atomic_reference_energies' not in config:
            config['atomic_reference_energies'] = {'enabled': False}
        return config

    def _setup_components(self):
        model_config = self.config['model']
        self.model = MGNN(**model_config).to(self.device)
        print(f"Model params: {sum(p.numel() for p in self.model.parameters())}")

        # ------------ optimizer selection (Adam / AdamW) ------------
        optim_config = self.config['optimizer']
        opt_type = optim_config.get('type', 'Adam')
        lr = optim_config.get('lr', 1e-4)
        weight_decay = optim_config.get('weight_decay', 0.0)

        if opt_type.lower() == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif opt_type.lower() == 'adamw':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")

        sched_config = self.config.get('scheduler', {})
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=float(sched_config.get('factor', 0.5)),
            patience=int(sched_config.get('patience', 10)),
            min_lr=float(sched_config.get('min_lr', 1e-6)),
        )

        loss_config = self.config['loss']
        # map normalization key name from config
        normalize_flag = self.config.get('normalization', {}).get('apply', True)
        self.loss_computer = LossComputer(
            energy_weight=loss_config['energy_weight'],
            force_weight=loss_config['force_weight'],
            normalize=normalize_flag,
            loss_type=loss_config.get('type', 'MSE'),
            huber_delta=loss_config.get('huber_delta', 1.0)
        ).to(self.device)
        
        # per-atom energy 统计（基于训练集，使用偏移后的能量）
        if normalize_flag:
            per_atom_energies = torch.tensor([
                float(self.train_dataset[i].energy) / float(self.train_dataset[i].natoms)
                for i in range(len(self.train_dataset))
            ], dtype=torch.float32)
            self.loss_computer.set_normalization_from_per_atom(per_atom_energies.to(self.device))
            print(f"偏移后能量统计 - 均值/标准差: {float(self.loss_computer.energy_mean):.6f}/{float(self.loss_computer.energy_std):.6f}")

    def _setup_datasets(self):
        dataset_config = self.config['dataset']
        self.full_dataset = WaterDataset(
            dataset_config['path'], 
            self.energy_manager,
            max_frames=dataset_config.get('max_frames')
        )

        training_config = self.config['training']
        val_size = int(len(self.full_dataset) * training_config.get('val_split', 0.1))
        train_size = len(self.full_dataset) - val_size

        self.train_dataset, self.val_dataset = random_split(
            self.full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config['training'].get('seed', 42))
        )

    def _setup_dataloaders(self):
        """使用自定义的 MyDataLoader（继承 PyG DataLoader，兼容 Batch）"""
        dataset_config = self.config['dataset']
        batch_size = dataset_config['batch_size']
        num_workers = dataset_config.get('num_workers', 0)

        # 使用自定义 MyDataLoader 来保证 cell/pbc 正确
        self.train_loader = MyDataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True
        )
        self.val_loader = MyDataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=True
        )

    def validate_data_format(self):
        """简化验证数据格式"""
        try:
            sample_batch = next(iter(self.train_loader))

            required_attrs = ['pos', 'atomic_numbers', 'energy', 'natoms', 'cell', 'pbc', 'batch']
            for attr in required_attrs:
                if not hasattr(sample_batch, attr):
                    print(f"✗ Missing attribute: {attr}")
                    return False

            batch_size = sample_batch.energy.shape[0]

            # If cell accidentally got flattened as [B*3,3], reshape back (backwards-compatible)
            if sample_batch.cell.dim() == 2 and sample_batch.cell.shape[1] == 3 and sample_batch.cell.shape[0] == batch_size * 3:
                sample_batch.cell = sample_batch.cell.view(batch_size, 3, 3)
                print("⚠ 自动修正 cell 形状为 [batch,3,3]")

            # 检查 cell 形状应为 [B,3,3]
            if sample_batch.cell.dim() != 3 or sample_batch.cell.shape[1:] != (3, 3):
                print(f"✗ Cell shape error: expected [{batch_size}, 3, 3], got {list(sample_batch.cell.shape)}")
                return False

            # If pbc is [3] (single) expand, or flattened [B*3] reshape back
            if sample_batch.pbc.dim() == 1 and sample_batch.pbc.shape[0] == 3:
                sample_batch.pbc = sample_batch.pbc.unsqueeze(0).repeat(batch_size, 1)
                print("⚠ 自动修正 pbc 形状为 [batch,3]")
            if sample_batch.pbc.dim() == 1 and sample_batch.pbc.shape[0] == batch_size * 3:
                sample_batch.pbc = sample_batch.pbc.view(batch_size, 3)
                print("⚠ 自动修正 pbc 形状为 [batch,3]")

            # 检查 pbc 形状应为 [B,3]
            if sample_batch.pbc.dim() != 2 or sample_batch.pbc.shape[1] != 3:
                print(f"✗ PBC shape error: expected [{batch_size}, 3], got {list(sample_batch.pbc.shape)}")
                return False

            print("✓ Data format is correct")
            
            # 验证能量偏移效果
            if self.energy_manager.enabled:
                print("✓ 原子基准能量偏移已应用")
                print(f"  样本能量范围: [{float(sample_batch.energy.min()):.3f}, {float(sample_batch.energy.max()):.3f}] eV")
            
            return True

        except Exception as e:
            print(f"✗ Data format validation failed: {e}")
            return False

    def _train_epoch(self, epoch: int, log_interval: int) -> Dict:
        """训练单个 epoch（使用 LossComputer 计算能量/力联合损失）"""
        self.model.train()
        running_stats = {"total_loss": 0, "energy_loss": 0, "force_loss": 0, "mae_per_atom": 0}
        n_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            batch = batch.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(batch)

            targets = {
                "energy": batch.energy,
                "forces": batch.forces,
                "natoms": batch.natoms
            }

            loss, stats = self.loss_computer(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            for k in running_stats:
                running_stats[k] += stats[k]
            n_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                avg_stats = {k: v / n_batches for k, v in running_stats.items()}
                print(
                    f"Epoch {epoch} [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss={avg_stats['total_loss']:.6f} | "
                    f"MAE/atom={avg_stats['mae_per_atom']:.6f}"
                )

        return {k: v / n_batches for k, v in running_stats.items()}

    def train(self):
        training_config = self.config.get("training", {})
        epochs = training_config.get("epochs", 100)
        log_interval = training_config.get("log_interval", 10)
        save_interval = training_config.get("save_interval", 10)
        patience = training_config.get("early_stopping_patience", 20)

        # warmup 参数
        warmup_epochs = training_config.get("warmup_epochs", 0)
        base_lr = self.optimizer.param_groups[0]["lr"]

        print(f"\n开始训练 - 总共 {epochs} 个 epoch")
        print(f"训练集大小: {len(self.train_dataset)}, 验证集大小: {len(self.val_dataset)}")
        print(f"批次大小: {self.config['dataset']['batch_size']}")

        total_start = time.time()  # 记录总时间

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()  # 记录 epoch 时间

            # ---------- warmup ----------
            if warmup_epochs > 0 and epoch <= warmup_epochs:
                warmup_lr = base_lr * epoch / warmup_epochs
                for g in self.optimizer.param_groups:
                    g["lr"] = warmup_lr
                print(f"[Warmup] epoch {epoch}/{warmup_epochs}, lr={warmup_lr:.6e}")

            # ---------- 训练 ----------
            train_stats = self._train_epoch(epoch, log_interval)
            val_stats = self._validate(epoch)

            # ---------- scheduler ----------
            if epoch > warmup_epochs:
                self.scheduler.step(val_stats["total_loss"])

            # ---------- 记录 ----------
            self._log_epoch_stats(epoch, epochs, train_stats, val_stats)

            epoch_time = time.time() - epoch_start
            print(f"⏱ Epoch {epoch} 用时: {epoch_time:.2f} 秒")

            # ---------- 保存模型 ----------
            if epoch % save_interval == 0:
                self._save_checkpoint(epoch, val_stats)

            # ---------- early stopping ----------
            if val_stats["total_loss"] < self.best_val_loss:
                self.best_val_loss = val_stats["total_loss"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_stats, is_best=True)
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    print(f"\n早停触发 (patience={patience})")
                    break

        total_time = time.time() - total_start
        print(f"\n训练完成！最佳验证损失: {self.best_val_loss:.6f}")
        print(f"总训练时间: {total_time/60:.2f} 分钟")

    def _validate(self, epoch: int) -> Dict:
        """验证"""
        self.model.eval()
        running_stats = {"total_loss": 0, "energy_loss": 0, "force_loss": 0, "mae_per_atom": 0}
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch = batch.to(self.device)
                outputs = self.model(batch)

                targets = {
                    "energy": batch.energy,
                    "forces": batch.forces,
                    "natoms": batch.natoms
                }

                _, stats = self.loss_computer(outputs, targets)

                for key in running_stats:
                    running_stats[key] += stats[key]
                n_batches += 1

        return {k: v / n_batches for k, v in running_stats.items()}

    def _log_epoch_stats(self, epoch: int, total_epochs: int,
                        train_stats: Dict, val_stats: Dict):
        print(f"\nEpoch {epoch}/{total_epochs} 完成")
        print(f"训练损失: {train_stats['total_loss']:.6f} "
              f"(能量: {train_stats['energy_loss']:.6f}, "
              f"力: {train_stats['force_loss']:.6f}, "
              f"MAE/atom: {train_stats['mae_per_atom']:.6f})")
        print(f"验证损失: {val_stats['total_loss']:.6f} "
              f"(能量: {val_stats['energy_loss']:.6f}, "
              f"力: {val_stats['force_loss']:.6f}, "
              f"MAE/atom: {val_stats['mae_per_atom']:.6f})")

    def _save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'energy_manager_config': {
                'enabled': self.energy_manager.enabled,
                'reference_energies': self.energy_manager.reference_energies,
                'default_energy': self.energy_manager.default_energy
            }
        }

        # 保存最新检查点
        torch.save(checkpoint, 'checkpoint_latest.pth')

        # 保存最佳模型
        if is_best:
            torch.save(checkpoint, 'best_model.pth')
            print(f"✓ 保存最佳模型 (epoch {epoch})")

        # 保存定期检查点
        if epoch % self.config['training'].get('save_interval', 10) == 0:
            torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pth')
            print(f"✓ 保存检查点 (epoch {epoch})")


def main():
    try:
        # 初始化训练器
        trainer = MGNNTrainer(config_path="config.yaml")
        # 开始训练
        trainer.train()
    except Exception as e:
        print("训练失败:")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()