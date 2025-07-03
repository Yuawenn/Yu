import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from ase.io import read
from ase.data import atomic_numbers
from models.egnn_clean.gcl import EGNN

class XYZForceEnergyDataset(Dataset):
    def __init__(self, xyz_file, max_atoms=30):
        self.frames = read(xyz_file, index=":", format="extxyz")
        self.max_atoms = max_atoms
        self.data = []
        elements = set()

        for frame in self.frames:
            if "TotEnergy" not in frame.info or "forces" not in frame.arrays:
                continue
            symbols = frame.get_chemical_symbols()
            elements.update(symbols)
            pos = frame.get_positions()
            forces = frame.arrays["forces"]
            energy = frame.info["TotEnergy"]
            self.data.append((symbols, torch.tensor(pos, dtype=torch.float32),
                              torch.tensor(forces, dtype=torch.float32),
                              torch.tensor(energy, dtype=torch.float32)))
        self.elem2idx = {e: i for i, e in enumerate(sorted(elements))}
        self.n_types = len(self.elem2idx)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        symbols, pos, forces, energy = self.data[idx]
        N = len(symbols)
        Z = torch.tensor([self.elem2idx[s] for s in symbols], dtype=torch.long)
        x = torch.zeros(self.max_atoms, 3)
        f = torch.zeros(self.max_atoms, 3)
        one_hot = torch.zeros(self.max_atoms, self.n_types)
        mask = torch.zeros(self.max_atoms, dtype=torch.bool)
        for i in range(N):
            one_hot[i, Z[i]] = 1.0
            x[i] = pos[i]
            f[i] = forces[i]
            mask[i] = True
        return {"one_hot": one_hot, "pos": x, "force": f, "mask": mask, "energy": energy}

def collate(batch):
    return {
        k: torch.stack([b[k] for b in batch])
        for k in batch[0]
    }

def compute_loss(pred_energy, true_energy, pred_force, true_force, mask, alpha=1.0, beta=1.0):
    l_e = F.mse_loss(pred_energy, true_energy)
    l_f = F.mse_loss(pred_force[mask], true_force[mask])
    return alpha * l_e + beta * l_f, l_e.item(), l_f.item()

def train():
    # 参数设置
    xyz_path = "your_data.xyz"  # ← 修改为你的文件名
    max_atoms = 30
    batch_size = 4
    epochs = 100
    lr = 1e-3
    logdir = "logs"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(logdir, exist_ok=True)

    # 数据集与加载器
    dataset = XYZForceEnergyDataset(xyz_path, max_atoms)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    n_types = dataset.n_types

    # 模型与优化器
    model = EGNN(
        in_node_nf=n_types,
        in_edge_nf=0,
        hidden_nf=64,
        device=device,
        n_layers=4,
        coords_weight=1.0,
        attention=False,
        node_attr=False
    ).to(device)
    energy_mlp = nn.Sequential(
        nn.Linear(64 + 3 + n_types, 64),
        nn.SiLU(),
        nn.Linear(64, 1)
    ).to(device)

    optimizer = torch.optim.Adam(list(model.parameters()) + list(energy_mlp.parameters()), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch in loader:
            oh = batch["one_hot"].to(device)         # (B, N, n_types)
            x = batch["pos"].to(device).requires_grad_(True)  # (B, N, 3)
            f_true = batch["force"].to(device)       # (B, N, 3)
            mask = batch["mask"].to(device)          # (B, N)
            e_true = batch["energy"].to(device).unsqueeze(-1)  # (B, 1)

            # forward pass
            output = model(h0=oh, x=x, edges=None, edge_attr=None,
                           node_mask=mask, edge_mask=None, n_nodes=max_atoms)
            h, _ = output.h, output.x
            feat = torch.cat([h, x, oh], dim=-1).sum(dim=1)
            e_pred = energy_mlp(feat)

            # 计算力
            f_pred = -torch.autograd.grad(e_pred.sum(), x, create_graph=True)[0]

            loss, le, lf = compute_loss(e_pred, e_true, f_pred, f_true, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[Epoch {epoch:03d}] Total Loss: {total_loss/len(loader):.4f} | Energy Loss: {le:.4f} | Force Loss: {lf:.4f}")

        # 保存模型
        if epoch % 10 == 0:
            torch.save({
                "model": model.state_dict(),
                "energy_mlp": energy_mlp.state_dict()
            }, os.path.join(logdir, f"checkpoint_{epoch}.pt"))

    print("✅ 训练完成，模型已保存。")

if __name__ == "__main__":
    train()
