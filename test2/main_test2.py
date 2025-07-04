import sys
import os
import logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import retrieve_dataloaders
from qm9.models import EGNN
import torch
import torch.optim
from torch import nn
from qm9 import utils as qm9_utils
import utils
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 参数设置
class Args:
    batch_size = 16
    epochs = 400
    cuda = torch.cuda.is_available()
    device = torch.device('cuda' if cuda else 'cpu')
    charge_power = 1
    node_attr = 0
    attention = 1
    n_layers = 6
    nf = 128
    num_workers = 0
    weight_decay = 1e-18
    lr = 1e-3
    property = 'E'  # 只预测能量E
    datadir = './xyzs'   # .npz 路径
    log_interval = 10
    test_interval = 1
    exp_name = 'exp_test2'
    outf = './logs'

args = Args()

# 配置日志输出到文件，带时间戳和INFO级别
logfile = 'train.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    handlers=[logging.FileHandler(logfile, mode='w')]
)

# 1. 数据加载
# retrieve_dataloaders 返回 dataloaders, charge_scale
# dataloaders: dict, charge_scale: tensor
# 你的 .npz 路径需在 datadir 下有 train.npz/valid.npz/test.npz

# retrieve_dataloaders 需要传入 batch_size, num_workers, datadir, property 四个参数
dataloaders, charge_scale = retrieve_dataloaders(args.batch_size, args.num_workers, args.datadir, args.property)

# 2. 计算 mean, mad
mean, mad = qm9_utils.compute_mean_mad(dataloaders, args.property)

# 3. 初始化模型
model = EGNN(
    in_node_nf=4,  
    in_edge_nf=0,
    hidden_nf=args.nf,
    device='cuda' if args.cuda else 'cpu',
    n_layers=args.n_layers,
    coords_weight=0,
    attention=(args.attention == 1),
    node_attr=args.node_attr
)
logging.info(model)
model = model.to(args.device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
loss_l1 = nn.L1Loss()

def train(epoch, loader, partition='train'):
    lr_scheduler.step()
    res = {'loss': 0, 'counter': 0, 'loss_arr':[]}
    for i, data in enumerate(loader):
        if partition == 'train':
            model.train()
            optimizer.zero_grad()
        else:
            model.eval()
        batch_size, n_nodes, _ = data['positions'].size()
        atom_positions = data['positions'].view(batch_size * n_nodes, -1).to(args.device)
        atom_mask = data['atom_mask'].view(batch_size * n_nodes, -1).to(args.device)
        edge_mask = data['edge_mask'].to(args.device)
        one_hot = data['one_hot'].to(args.device)
        charges = data['charges'].to(args.device)
        nodes = qm9_utils.preprocess_input(one_hot, charges, args.charge_power, charge_scale, args.device)
        print("nodes shape:", nodes.shape)
        nodes = nodes.view(batch_size * n_nodes, -1)
        edges = qm9_utils.get_adj_matrix(n_nodes, batch_size, args.device)
        label = data[args.property].to(args.device)
        # 归一化标签用于训练
        norm_label = (label - mean) / mad
        pred = model(h0=nodes, x=atom_positions, edges=edges, edge_attr=None, node_mask=atom_mask, edge_mask=edge_mask, n_nodes=n_nodes)

        # 训练 loss 使用归一化值
        loss = loss_l1(pred, norm_label)

        # 反归一化预测值和标签（仅用于输出显示）
        #pred_unnorm = pred * mad + meann
        #label_unnorm = label * mad + meann

        # 应用单位转换：Hartree -> eV
        #qm9_to_eV = {'E': 27.2114}
        #pred_unnorm_eV = pred_unnorm * qm9_to_eV[args.property]
        #label_unnorm_eV = label_unnorm * qm9_to_eV[args.property]

        # 保存 eV 单位下的结果
        #all_preds.extend(pred_unnorm_eV.cpu().numpy())
        #all_labels.extend(label_unnorm_eV.cpu().numpy())

        # 在 eV 单位下计算 loss（用于日志打印）
        #loss_eV = loss_l1(pred_unnorm_eV, label_unnorm_eV)
        
        if partition == 'train':
            loss.backward()
            optimizer.step()
        res['loss'] += loss.item() * batch_size
        res['counter'] += batch_size
        res['loss_arr'].append(loss.item())
    return res['loss'] / res['counter']

if __name__ == "__main__":
    res = {
        'epochs': [],
        'train_losess': [],
        'val_losess': [],
        'test_losess': [],
        'best_val': 1e10,
        'best_test': 1e10,
        'best_epoch': 0
    }

    # 收集所有测试数据的真实值和预测值
    all_preds = []
    all_labels = []

    for epoch in range(0, args.epochs):
        train_loss = train(epoch, dataloaders['train'], partition='train')
        if epoch % args.test_interval == 0:
            val_loss = train(epoch, dataloaders['valid'], partition='valid')
            test_loss = train(epoch, dataloaders['test'], partition='test')
            res['epochs'].append(epoch)
            res['train_losess'].append(train_loss)
            res['val_losess'].append(val_loss)
            res['test_losess'].append(test_loss)
            if val_loss < res['best_val']:
                res['best_val'] = val_loss
                res['best_test'] = test_loss
                res['best_epoch'] = epoch
        logging.info("Epoch %d: train loss: %.4f \t val loss: %.4f \t test loss: %.4f (unit: normalized)" %
                         (epoch, train_loss, val_loss, test_loss))

            # 在最后一个 epoch 或最佳 epoch 收集预测值和标签用于可视化
        if epoch == args.epochs - 1 or epoch == res['best_epoch']:
                model.eval()
                with torch.no_grad():
                    for data in dataloaders['test']:
                        batch_size, n_nodes, _ = data['positions'].size()
                        
                        # 预加载数据到设备
                        positions = data['positions'].to(args.device)
                        atom_mask = data['atom_mask'].to(args.device)
                        edge_mask = data['edge_mask'].to(args.device)
                        one_hot = data['one_hot'].to(args.device)
                        charges = data['charges'].to(args.device)
                        
                        # 重构预处理步骤
                        nodes = qm9_utils.preprocess_input(one_hot, charges, 
                                                       args.charge_power, charge_scale, args.device)
                        nodes = nodes.view(batch_size * n_nodes, -1)
                        
                        # 提前计算边矩阵
                        edges = qm9_utils.get_adj_matrix(n_nodes, batch_size, args.device)
                        
                        # 获取并归一化标签
                        label = data[args.property].to(args.device)
                        norm_label = (label - mean) / mad  # 使用更具描述性的变量名
                        
                        # 前向传播
                        pred = model(h0=nodes, x=positions.view(batch_size * n_nodes, -1),
                                   edges=edges, edge_attr=None, node_mask=atom_mask.view(batch_size * n_nodes, -1),
                                   edge_mask=edge_mask, n_nodes=n_nodes)
                        
                        # 反归一化用于评估
                        pred_unnorm = (pred * mad + mean).cpu().numpy()
                        label_unnorm = (label * mad + mean).cpu().numpy()
                        
                        all_preds.extend(pred_unnorm)
                        all_labels.extend(label_unnorm)

    # 绘制 Loss 曲线
    plt.figure()
    plt.plot(res['epochs'][1:], res['train_losess'][1:], label='Train Loss')
    plt.plot(res['epochs'][1:], res['val_losess'][1:], label='Validation Loss')
    plt.plot(res['epochs'][1:], res['test_losess'][1:], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Normalized Loss')
    plt.title('Loss Curves (from epoch 1)')
    plt.legend()
    plt.savefig('loss_curves_normalized.png')
    plt.close()

    # 绘制预测值 vs 真实值 回归图
    mae = mean_absolute_error(all_labels, all_preds)
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    r2 = r2_score(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    plt.scatter(all_labels, all_preds, alpha=0.6, label='Predicted vs True')
    min_val = min(min(all_labels), min(all_preds))
    max_val = max(max(all_labels), max(all_preds))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal: y=x')
    plt.xlabel('True Energy (eV)')
    plt.ylabel('Predicted Energy (eV)')
    plt.title('Regression Plot of True vs Predicted Energy\nMAE: {:.4f}, RMSE: {:.4f}, R²: {:.4f}'.format(mae, rmse, r2))