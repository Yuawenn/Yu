import numpy as np
from torch.utils.data import Dataset, DataLoader

class DebugNpzDataset(Dataset):
    def __init__(self, npz_file_path):
        print('加载npz文件:', npz_file_path)
        self.data = np.load(npz_file_path)
        self.npz_file_path = npz_file_path
    def __len__(self):
        return len(self.data['one_hot'])
    def __getitem__(self, idx):
        print(f'getitem one_hot shape for idx {idx}:', self.data['one_hot'][idx].shape)
        return {k: self.data[k][idx] for k in self.data.files}

def get_debug_loader(npz_path, batch_size=16):
    dataset = DebugNpzDataset(npz_path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True) 