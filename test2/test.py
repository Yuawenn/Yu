import numpy as np

# 检查train.npz
npz_path = 'xyzs/qm9/train.npz'
data = np.load(npz_path)
charges = data['charges']

for idx, c in enumerate(charges):
    if c.shape[0] != 192:
        print(f"第 {idx} 个分子的原子数为 {c.shape[0]}，不是192")

print('字段名:', data.files)
print('one_hot shape:', data['one_hot'].shape)
print('charges shape:', data['charges'].shape)
print('max charge:', data['charges'].max())
print('min charge:', data['charges'].min())

# 检查one_hot最后一维是否为15
if data['one_hot'].shape[-1] == 15:
    print('✅ one_hot最后一维为15，符合EGNN输入要求')
else:
    print('❌ one_hot最后一维不是15，请检查数据处理流程')

# 检查one_hot内容（前5个原子的编码）
print('前5个原子的one_hot编码:')
print(data['one_hot'][0, :5, :])

# 检查charges内容（前5个原子的编号）
print('前5个原子的charges:')
print(data['charges'][0, :5])

print("npz path:", loader.dataset.data_path if hasattr(loader.dataset, 'data_path') else "unknown")