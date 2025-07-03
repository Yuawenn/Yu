import torch
import torch.nn as nn
from egnn_clean.egnn_clean import E_GCL, get_edges_batch


class EGNNForceEnergyModel(nn.Module):
    def __init__(self, in_node_nf=1, hidden_nf=64, out_node_nf=1, in_edge_nf=1):
        super().__init__()
        self.egcl = E_GCL(
            input_nf=in_node_nf,
            output_nf=hidden_nf,
            hidden_nf=hidden_nf,
            edges_in_d=in_edge_nf,
            act_fn=torch.nn.SiLU()
        )
        self.energy_mlp = nn.Sequential(
            nn.Linear(hidden_nf, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, 1)
        )
        self.out_node_nf = out_node_nf
        self.hidden_nf = hidden_nf

    def forward(self, h, x, n_nodes, batch_size):
        device = h.device
        edges, edge_attr = get_edges_batch(n_nodes=n_nodes, batch_size=batch_size)
        edges = [e.to(device) for e in edges]
        edge_attr = edge_attr.to(device)
        # E_GCL expects edge_index as [2, num_edges] shape
        edge_index = torch.stack(edges, dim=0)
        h_out, x_out, _ = self.egcl(h, edge_index, x, edge_attr=edge_attr)

        # 每个分子的能量是所有节点能量之和
        h_per_graph = h_out.view(batch_size, n_nodes, -1)
        node_energies = self.energy_mlp(h_per_graph)  # [B, N, 1]
        mol_energy = node_energies.sum(dim=1)  # [B, 1]

        # 返回预测坐标，预测能量
        return x_out, mol_energy


