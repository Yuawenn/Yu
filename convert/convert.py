import torch
import numpy as np
from ase.io import read
from torch_geometric.nn import radius_graph
from models.egnn_clean.egnn_clean import EGNN
import os

def read_extended_xyz(xyz_path):
    """
    读取带有 Properties=species:S:1:pos:R:3:force:R:3:Z:I:1 的 extended xyz 文件
    并提取 positions, Z, species
    """
    with open(xyz_path, "r") as f:
        lines = f.readlines()

    # 按照每帧提取
    frames = []
    idx = 0
    while idx < len(lines):
        num_atoms = int(lines[idx].strip())
        comment_line = lines[idx + 1].strip()
        atom_lines = lines[idx + 2: idx + 2 + num_atoms]

        positions = []
        atomic_numbers = []
        species = []
        for line in atom_lines:
            tokens = line.strip().split()
            species.append(tokens[0])
            pos = list(map(float, tokens[1:4]))
            Z = int(tokens[-1])
            positions.append(pos)
            atomic_numbers.append(Z)

        frame = {
            "positions": np.array(positions, dtype=np.float32),
            "Z": np.array(atomic_numbers, dtype=np.int64),
            "species": species
        }
        frames.append(frame)
        idx += 2 + num_atoms

    return frames

def xyz_to_egnn_input_from_extended(xyz_path, cutoff=5.0):
    frames = read_extended_xyz(xyz_path)

    all_pos = []
    all_feats = []
    batch_size = len(frames)
    n_nodes = len(frames[0]["Z"])  # 假设每帧原子数一致

    for frame in frames:
        pos = frame["positions"]  # shape: (n_atoms, 3)
        Z = frame["Z"]  # shape: (n_atoms,)
        x = torch.tensor(pos, dtype=torch.float32)
        h = torch.tensor(Z[:, None], dtype=torch.float32)  # 作为原子特征
        all_pos.append(x)
        all_feats.append(h)

    x = torch.cat(all_pos, dim=0)  # (batch_size * n_nodes, 3)
    h = torch.cat(all_feats, dim=0)  # (batch_size * n_nodes, 1)

    # 构造 batch index
    batch_index = torch.arange(batch_size).repeat_interleave(n_nodes)

    # 构建边：基于距离的邻接图
    edges = radius_graph(x, r=cutoff, batch=batch_index, loop=False)

    # 构建边特征：使用距离
    src, dst = edges
    edge_attr = torch.norm(x[src] - x[dst], dim=1, keepdim=True)  # shape: (n_edges, 1)

    return h, x, edges, edge_attr

# =========================
# ✅ 用法举例
# =========================
# 假设你有个模型叫 egnn，并已初始化
# from egnn_clean import EGNN, get_edges_batch
# egnn = EGNN(in_node_nf=1, hidden_nf=32, out_node_nf=1, in_edge_nf=1)

# 输入文件
xyz_file = os.path.join(os.path.dirname(__file__), "water.xyz")

# 初始化模型（参数根据EGNN类定义填写）
egnn_model = EGNN(in_node_nf=1, hidden_nf=32, out_node_nf=1, in_edge_nf=1)

# 转换为 EGNN 输入
h, x, edges, edge_attr = xyz_to_egnn_input_from_extended(xyz_file)

# 送入模型
h_out, x_out = egnn_model(h, x, edges, edge_attr)
# 输出模型的输入和输出到log，方便调试
print("输入特征 h:", h.shape, h)
print("输入坐标 x:", x.shape, x)
print("输入边 edges:", edges)
print("输入边特征 edge_attr:", edge_attr.shape, edge_attr)
print("输出 h_out:", h_out.shape, h_out)
print("输出 x_out:", x_out.shape, x_out)

