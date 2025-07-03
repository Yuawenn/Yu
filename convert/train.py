import torch
from egnn_clean.egnn_clean import EGNN, get_edges_batch


def parse_multiframe_xyz(filepath):
    """
    解析多帧.xyz文件，返回每帧的 h 和 x 张量
    h: [num_atoms, 1]   # 原子序数
    x: [num_atoms, 3]   # 原子位置
    """
    h_all, x_all = [], []

    with open(filepath, 'r') as f:
        lines = f.readlines()

    idx = 0
    while idx < len(lines):
        if lines[idx].strip() == '':
            idx += 1
            continue

        try:
            num_atoms = int(lines[idx].strip())
        except ValueError:
            break

        idx += 2  # 跳过注释行

        atoms = lines[idx:idx + num_atoms]
        x = []
        h = []

        for line in atoms:
            parts = line.strip().split()
            pos = list(map(float, parts[1:4]))
            Z = int(parts[7])  # 原子序数
            x.append(pos)
            h.append([Z])      # 保留二维形状

        x_all.append(torch.tensor(x, dtype=torch.float32))
        h_all.append(torch.tensor(h, dtype=torch.float32))

        idx += num_atoms

    return h_all, x_all


def build_batch(h_list, x_list):
    """
    将多帧h和x数据拼接成EGNN要求的 [B*N, F] 格式
    """
    batch_size = len(h_list)
    n_nodes = h_list[0].shape[0]  # 假设每帧原子数相同

    h = torch.cat(h_list, dim=0)      # [B*N, 1]
    x = torch.cat(x_list, dim=0)      # [B*N, 3]
    edges, edge_attr = get_edges_batch(n_nodes, batch_size)  # 全连接图

    return h, x, edges, edge_attr, batch_size, n_nodes


def main():
    xyz_file = 'water.xyz'  # ← 替换为你的文件名
    h_list, x_list = parse_multiframe_xyz(xyz_file)

    h, x, edges, edge_attr, B, N = build_batch(h_list, x_list)

    model = EGNN(in_node_nf=1, hidden_nf=32, out_node_nf=1, in_edge_nf=1)

    h_out, x_out = model(h, x, edges, edge_attr)

    print(f"EGNN输出 h.shape = {h_out.shape}, x.shape = {x_out.shape}")


if __name__ == '__main__':
    main()
