import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataloader import XYZFrameDataset, collate_fn
from model import EGNNForceEnergyModel
import yaml
import os
import logging
from datetime import datetime


def compute_mean_mad(dataset):
    all_labels = torch.cat([item['energy'] for item in dataset], dim=0)
    mean = all_labels.mean()
    mad = (all_labels - mean).abs().mean()
    return mean.item(), mad.item()


def train(model, dataloader, optimizer, device, config, mean, mad):
    model.train()
    total_loss = 0
    loss_force_weight = config['train'].get('loss_force_weight', 1)
    for batch in dataloader:
        h = batch['h'].to(device)
        x = batch['x'].to(device)
        energy_gt = batch['energy'].to(device)
        forces_gt = batch['forces'].to(device)
        n_nodes = batch['n_nodes']
        batch_size = batch['batch_size']

        optimizer.zero_grad()
        x_pred, energy_pred = model(h, x, n_nodes, batch_size)

        # 归一化能量标签和预测
        energy_pred_norm = (energy_pred - mean) / mad
        energy_gt_norm = (energy_gt - mean) / mad
        loss_e = nn.MSELoss()(energy_pred_norm, energy_gt_norm)
        loss_f = nn.MSELoss()(x_pred - x, -forces_gt)
        loss = loss_e + loss_force_weight * loss_f

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device, config, mean, mad):
    model.eval()
    total_loss = 0
    loss_force_weight = config['train'].get('loss_force_weight', 1)
    with torch.no_grad():
        for batch in dataloader:
            h = batch['h'].to(device)
            x = batch['x'].to(device)
            energy_gt = batch['energy'].to(device)
            forces_gt = batch['forces'].to(device)
            n_nodes = batch['n_nodes']
            batch_size = batch['batch_size']
            x_pred, energy_pred = model(h, x, n_nodes, batch_size)
            # 还原能量预测
            energy_pred_restore = mad * energy_pred + mean
            loss_e = nn.MSELoss()(energy_pred_restore, energy_gt)
            loss_f = nn.MSELoss()(x_pred - x, -forces_gt)
            loss = loss_e + loss_force_weight * loss_f
            total_loss += loss.item()
    return total_loss / len(dataloader)


def main():
    # 设置日志记录
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    dataset = XYZFrameDataset(filepath=config['dataset']['path'])
    mean, mad = compute_mean_mad(dataset)
    n = len(dataset)
    # 修正：random_split 应该从 torch.utils.data 导入，而不是 torch
    from torch.utils.data import random_split
    train_size = int(n * 0.8)
    val_size = n - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=config['dataset']['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=config['dataset']['batch_size'], shuffle=False, collate_fn=collate_fn)

    model = EGNNForceEnergyModel(
        in_node_nf=config['model']['in_node_nf'],
        hidden_nf=config['model']['hidden_nf'],
        out_node_nf=config['model']['out_node_nf'],
        in_edge_nf=config['model']['in_edge_nf']
    ).to(device)

    from torch.optim.adam import Adam
    optimizer = Adam(model.parameters(), lr=config['train']['lr'], weight_decay=config['train']['weight_decay'])

    for epoch in range(config['train']['epochs']):
        train_loss = train(model, train_loader, optimizer, device, config, mean, mad)
        val_loss = evaluate(model, val_loader, device, config, mean, mad)
        logging.info(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

    torch.save(model.state_dict(), "egnn_model.pt")
    logging.info("Model saved as egnn_model.pt")


if __name__ == '__main__':
    main()
