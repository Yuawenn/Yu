import torch
import os
import urllib.request
import numpy as np
from process import process_xyz_files
import random

charge_dict = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}

def process_xyz_like_gdb9(datafile):
    lines = [line.decode('UTF-8') for line in datafile.readlines()]
    num_atoms = int(lines[0])
    # 第二行是分子属性，可以按需解析
    mol_props = lines[1].strip()
    atom_lines = lines[2:2+num_atoms]

    atom_charges, atom_positions = [], []
    for line in atom_lines:
        atom, posx, posy, posz, *_ = line.split()
        # 尝试优先用charge_dict，否则用最后一列（Z），如果Z不是整数则用默认值1
        if atom in charge_dict:
            atom_charges.append(charge_dict[atom])
        else:
            try:
                Z = int(_[-1])
            except (IndexError, ValueError):
                Z = 1  # 默认值
            atom_charges.append(Z)
        atom_positions.append([float(posx), float(posy), float(posz)])

    
    molecule = {
        'num_atoms': torch.tensor(num_atoms),
        'charges': torch.tensor(atom_charges),
        'positions': torch.tensor(atom_positions)
    }
    return molecule

def is_int(s):
    try:
        int(s)
        return True
    except:
        return False

def cleanup_file(filename, cleanup=True):
    if cleanup and os.path.exists(filename):
        os.remove(filename)

def gen_splits_gdb9(xyz_dir, cleanup=True):    
    gdb9_url_excluded = 'https://springernature.figshare.com/ndownloader/files/3195395'
    gdb9_txt_excluded = os.path.join(xyz_dir, 'uncharacterized.txt')
    urllib.request.urlretrieve(gdb9_url_excluded, filename=gdb9_txt_excluded)

    with open(gdb9_txt_excluded) as f:
        lines = f.readlines()
        excluded_strings = [line.split()[0] for line in lines if len(line.split()) > 0]
    excluded_idxs = [int(idx) - 1 for idx in excluded_strings if is_int(idx)]

    Ngdb9 = 133885
    Nexcluded = 3054
    included_idxs = np.array(sorted(list(set(range(Ngdb9)) - set(excluded_idxs))))
    Nmols = Ngdb9 - Nexcluded

    Ntrain = 100000
    Ntest = int(0.1 * Nmols)
    Nvalid = Nmols - (Ntrain + Ntest)

    np.random.seed(0)
    data_perm = np.random.permutation(Nmols)
    train, valid, test, extra = np.split(data_perm, [Ntrain, Ntrain+Nvalid, Ntrain+Nvalid+Ntest])
    assert(len(extra) == 0)

    train = included_idxs[train]
    valid = included_idxs[valid]
    test = included_idxs[test]

    splits = {'train': train, 'valid': valid, 'test': test}
    cleanup_file(gdb9_txt_excluded, cleanup)
    return splits

xyz_dir = './xyzs'  # 请确认这个路径存在，且是文件夹

if not os.path.exists(xyz_dir):
    raise FileNotFoundError(f"{xyz_dir} does not exist.")

def to_numpy_safe(v):
    if hasattr(v, 'numpy'):
        return v.numpy()
    elif isinstance(v, list) and len(v) > 0 and hasattr(v[0], 'numpy'):
        arrs = [x.numpy() for x in v]
        # 如果是三维的（如one_hot），直接stack，不reshape
        if arrs[0].ndim == 2:
            return np.stack(arrs)
        else:
            return np.stack([x.reshape(-1) for x in arrs])
    else:
        arrs = [np.array(x) for x in v]
        if arrs[0].ndim == 2:
            return np.stack(arrs)
        else:
            return np.stack([x.reshape(-1) for x in arrs])

def process_xyz_multiframe(datafile):
    # 读取所有行
    lines = [line.decode('UTF-8') for line in datafile.readlines()]
    frames = []
    idx = 0
    while idx < len(lines):
        num_atoms = int(lines[idx])
        mol_props = lines[idx+1].strip()
        # 提取 TotEnergy= 后面的能量
        E = None
        for item in mol_props.split():
            if item.startswith('TotEnergy='):
                E = float(item.split('=')[1])
                break
        if E is None:
            raise ValueError(f"TotEnergy not found in line: {mol_props}")
        atom_lines = lines[idx+2:idx+2+num_atoms]
        atom_charges, atom_positions = [], []
        for line in atom_lines:
            atom, posx, posy, posz, *_ = line.split()
            # 尝试优先用charge_dict，否则用最后一列（Z），如果Z不是整数则用默认值1
            if atom in charge_dict:
                atom_charges.append(charge_dict[atom])
            else:
                try:
                    Z = int(_[-1])
                except (IndexError, ValueError):
                    Z = 1  # 默认值
                atom_charges.append(Z)
            atom_positions.append([float(posx), float(posy), float(posz)])
        molecule = {
            'num_atoms': torch.tensor(num_atoms),
            'charges': torch.tensor(atom_charges),
            'positions': torch.tensor(atom_positions),
            'E': torch.tensor(E)
        }
        frames.append(molecule)
        idx += 2 + num_atoms
    return frames

# 收集所有帧
all_frames = []
for fname in os.listdir(xyz_dir):
    if fname.endswith('.xyz'):
        xyz_path = os.path.join(xyz_dir, fname)
        with open(xyz_path, 'rb') as f:
            frames = process_xyz_multiframe(f)
            all_frames.extend(frames)

print(f"Total frames: {len(all_frames)}")

# 随机打乱并分割 7:2:1
random.seed(16)
random.shuffle(all_frames)
n_total = len(all_frames)
n_train = int(n_total * 0.7)
n_valid = int(n_total * 0.2)
n_test = n_total - n_train - n_valid

train_frames = all_frames[:n_train]
valid_frames = all_frames[n_train:n_train+n_valid]
test_frames = all_frames[n_train+n_valid:]

splits = {'train': train_frames, 'valid': valid_frames, 'test': test_frames}

def charges_to_onehot(charges, num_atoms):
    # charges: (N, max_atoms)
    # 返回: (N, max_atoms, 15)
    one_hot = np.zeros((charges.shape[0], charges.shape[1], 15), dtype=np.float32)
    for i in range(charges.shape[0]):
        for j in range(int(num_atoms[i])):
            charge = charges[i, j]
            if 1 <= charge <= 15:
                one_hot[i, j, int(charge)-1] = 1.0
    return one_hot

output_dir = os.path.join(xyz_dir, "qm9")
os.makedirs(output_dir, exist_ok=True)

for split, frames in splits.items():
    if not frames:
        continue
    all_data = {}
    for key in frames[0].keys():
        if key in ['E', 'num_atoms']:
            all_data[key] = [frame[key].item() for frame in frames]
        else:
            all_data[key] = [frame[key] for frame in frames]
    # 生成one-hot
    charges = [np.array(x).reshape(-1) for x in all_data['charges']]
    assert all(c.shape == (192,) for c in charges), f"有charges shape不是(192,): {[c.shape for c in charges]}"
    charges = np.stack(charges)
    all_data['charges'] = charges
    positions = [np.array(x).reshape(192, 3) for x in all_data['positions']]
    assert all(p.shape == (192, 3) for p in positions), f"有positions shape不是(192,3): {[p.shape for p in positions]}"
    positions = np.stack(positions)
    all_data['positions'] = positions
    num_atoms = to_numpy_safe(all_data['num_atoms'])
    one_hot = charges_to_onehot(charges, num_atoms)
    # 检查one_hot shape和非零列
    print(f"one_hot shape before save: {one_hot.shape}")
    print("one_hot nonzero columns:", np.where(one_hot.sum(axis=(0,1)) > 0)[0])
    assert one_hot.shape[1:] == (192, 15), f"one_hot shape错误: {one_hot.shape}"
    all_data['one_hot'] = one_hot  # shape: (N, 192, 15)
    npz_path = os.path.join(output_dir, f"{split}.npz")
    np.savez_compressed(
        npz_path,
        **{k: to_numpy_safe(v) for k, v in all_data.items()}
    )
    print(f"Saved {split} set to {npz_path} ({len(frames)} frames)")

    num_atoms_list = [int(x) for x in all_data['num_atoms']]
    print("所有分子的原子数统计：", set(num_atoms_list))
    print("每个分子的原子数：", num_atoms_list)

# 检查保存的npz文件
for split in ['train', 'valid', 'test']:
    npz_path = os.path.join(output_dir, f"{split}.npz")
    data = np.load(npz_path)
    print(f"{split} one_hot shape:", data['one_hot'].shape)
