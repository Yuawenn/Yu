import sys
import os
import logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import retrieve_dataloaders
from qm9.models import EGNN
import torch
# import torch.optim
import torch.optim
from torch import nn
from qm9 import utils as qm9_utils
import utils
import matplotlib.pyplot as plt
import numpy as np

# 参数设置
class Args:
    batch_size = 16
    epochs = 200
    cuda = torch.cuda.is_available()
    device = torch.device('cuda' if cuda else 'cpu')
    charge_power = 1
    node_attr = 0
    attention = 1
    n_layers = 4
    nf = 128
    num_workers = 0
    weight_decay = 1e-8
    lr = 5e-4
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
meann, mad = qm9_utils.compute_mean_mad(dataloaders, args.property)

# 3. 初始化模型
model = EGNN(
    in_node_nf=2,  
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
# lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
loss_l1 = nn.L1Loss()

def train(epoch, loader, partition='train'):
    # lr_scheduler.step()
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
        norm_label = (label - meann) / mad
        pred = model(h0=nodes, x=atom_positions, edges=edges, edge_attr=None, node_mask=atom_mask, edge_mask=edge_mask, n_nodes=n_nodes)
        loss = loss_l1(pred, norm_label)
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
    for epoch in range(0, args.epochs):
        train_loss = train(epoch, dataloaders['train'], partition='train')
        # lr_scheduler.step()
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
            logging.info("Epoch %d: train loss: %.4f \t val loss: %.4f \t test loss: %.4f (单位：归一化能量)" % (epoch, train_loss, val_loss, test_loss))
            logging.info("Best: val loss: %.4f \t test loss: %.4f \t epoch %d (单位：归一化能量)" % (res['best_val'], res['best_test'], res['best_epoch']))

    # 画三条曲线
    plt.figure()
    # 只画从第二圈（epoch=1）开始的loss
    plt.plot(res['epochs'][1:], res['train_losess'][1:], label='Train Loss')
    plt.plot(res['epochs'][1:], res['val_losess'][1:], label='Validation Loss')
    plt.plot(res['epochs'][1:], res['test_losess'][1:], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curves (from epoch 1)')
    plt.legend()
    plt.savefig('loss_curves.png')
    plt.close()
