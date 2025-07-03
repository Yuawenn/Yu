import torch
from torch.utils.data import Dataset
import os


class XYZFrameDataset(Dataset):
    def __init__(self, filepath, transform=None):
        self.filepath = filepath
        self.transform = transform
        self.h_list, self.x_list, self.energy_list, self.force_list = self._parse_xyz(filepath)

    def _parse_xyz(self, filepath):
        with open(filepath, 'r') as f:
            lines = f.readlines()

        idx = 0
        h_all, x_all, e_all, f_all = [], [], [], []

        while idx < len(lines):
            if lines[idx].strip() == '':
                idx += 1
                continue

            try:
                num_atoms = int(lines[idx].strip())
            except ValueError:
                break
            
            energy_line = lines[idx + 1]
            if 'TotEnergy=' in energy_line:
                energy = float(energy_line.split('TotEnergy=')[1].split()[0])
            else:
                energy = 0.0

            idx += 2
            atom_lines = lines[idx:idx + num_atoms]

            x, h, f = [], [], []
            for line in atom_lines:
                parts = line.strip().split()
                pos = list(map(float, parts[1:4]))
                frc = list(map(float, parts[4:7]))
                Z = int(parts[7])

                x.append(pos)
                f.append(frc)
                h.append([Z])

            x_all.append(torch.tensor(x, dtype=torch.float32))
            h_all.append(torch.tensor(h, dtype=torch.float32))
            f_all.append(torch.tensor(f, dtype=torch.float32))
            e_all.append(torch.tensor([energy], dtype=torch.float32))

            idx += num_atoms

        return h_all, x_all, e_all, f_all

    def __len__(self):
        return len(self.h_list)

    def __getitem__(self, idx):
        sample = {
            'h': self.h_list[idx],
            'x': self.x_list[idx],
            'energy': self.energy_list[idx],
            'forces': self.force_list[idx],
        }
        if self.transform:
            sample = self.transform(sample)
        return sample

def collate_fn(batch):
    h = torch.cat([item['h'] for item in batch], dim=0)
    x = torch.cat([item['x'] for item in batch], dim=0)
    energy = torch.stack([item['energy'] for item in batch])
    forces = torch.cat([item['forces'] for item in batch], dim=0)
    
    batch_size = len(batch)
    n_nodes = batch[0]['x'].shape[0]

    return {
        'h': h,  # [B*N, 1]
        'x': x,  # [B*N, 3]
        'energy': energy,  # [B, 1]
        'forces': forces,  # [B*N, 3]
        'batch_size': batch_size,
        'n_nodes': n_nodes
    }
