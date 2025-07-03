def process_my_xyz(datafile):
    import torch

    charge_dict = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}  # 可扩展

    lines = [line.decode('utf-8').strip() for line in datafile.readlines()]
    
    num_atoms = int(lines[0])
    atom_lines = lines[2:2 + num_atoms]  # 跳过能量行

    atom_types = []
    positions = []
    forces = []
    charges = []

    for line in atom_lines:
        parts = line.split()
        atom = parts[0]
        x, y, z = map(float, parts[1:4])
        fx, fy, fz = map(float, parts[4:7])
        Z = int(parts[7])

        atom_types.append(atom)
        positions.append([x, y, z])
        forces.append([fx, fy, fz])
        charges.append(Z)  # 或 charge_dict[atom]

    molecule = {
        'num_atoms': torch.tensor(len(atom_types), dtype=torch.long),
        'positions': torch.tensor(positions, dtype=torch.float32),
        'forces': torch.tensor(forces, dtype=torch.float32),
        'charges': torch.tensor(charges, dtype=torch.long)
    }

    return molecule


data = process_xyz_files(
    data='path_to_xyz_data_folder_or_tar',
    process_file_fn=process_my_xyz,
    file_ext='.xyz',  # 根据你的实际扩展名调整
    file_idx_list=None,  # 如需划分训练/测试集可设置为 [0,1,2,...]
    stack=True
)
