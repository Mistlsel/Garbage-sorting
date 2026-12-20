import os
import json
import argparse
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from backend.dataset import get_dataloaders
from backend.models import get_resnet18, get_baseline_cnn


# ---------------------- 可复现性 ----------------------
def set_seed(seed=42):
    """固定所有随机源，保证对比实验公平、结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------- 训练 / 验证单轮 ----------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc='训练', leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc='验证', leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# ---------------------- 主流程 ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'baseline'],
                        help='resnet18=迁移学习, baseline=轻量级CNN')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--data_dir', type=str, default='splits')
    parser.add_argument('--save_dir', type=str, default='models')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    os.makedirs(args.save_dir, exist_ok=True)

    # ---------- 1. 加载数据 ----------
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # ---------- 2. 保存权威类别映射（关键修复）----------
    # ImageFolder 按文件夹名字母序生成 class_to_idx，
    # 这里把它落盘，推理端必须读取同一份文件，禁止手写顺序。
    class_names = list(train_loader.dataset.classes)
    class_to_idx = dict(train_loader.dataset.class_to_idx)
    print(f'类别映射（索引 -> 类别）: {class_names}')

    names_path = os.path.join(args.save_dir, 'class_names.json')
    with open(names_path, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.save_dir, 'class_to_idx.json'), 'w', encoding='utf-8') as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)
    print(f'✅ 类别映射已保存: {names_path}')

    # ---------- 3. 构建模型 ----------
    num_classes = len(class_names)
    if args.model == 'resnet18':
        model = get_resnet18(num_classes=num_classes)
        tag = 'resnet18'
    else:
        model = get_baseline_cnn(num_classes=num_classes)
        tag = 'baseline'
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'模型: {args.model} | 总参数: {total_params/1e6:.2f}M | 可训练: {trainable_params/1e6:.2f}M')

    # ---------- 4. 训练循环 ----------
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    ckpt_name = f'best_model_{tag}.pth'
    ckpt_path = os.path.join(args.save_dir, ckpt_name)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc)

        print(f'Epoch {epoch:02d}/{args.epochs} | '
              f'训练 Loss={tr_loss:.4f} Acc={tr_acc:.4f} | '
              f'验证 Loss={va_loss:.4f} Acc={va_acc:.4f} | '
              f'LR={optimizer.param_groups[0]["lr"]:.6f}')

        # 只保留验证集最优权重
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': va_acc,
                'class_names': class_names,
                'arch': args.model,
            }, ckpt_path)
            print(f'   ↳ 保存最优模型 (val_acc={va_acc:.4f}) -> {ckpt_path}')

    # ---------- 5. 测试集最终评估 ----------
    print('\n' + '=' * 50)
    print('加载最优权重，在测试集上评估...')
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)
    print(f'测试集 Loss={te_loss:.4f} | 测试集 Accuracy={te_acc:.4f}')

    # ---------- 6. 保存训练历史与实验记录 ----------
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(os.path.join(args.save_dir, f'history_{tag}_{ts}.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    record = {
        'timestamp': ts,
        'arch': args.model,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'seed': args.seed,
        'device': str(device),
        'best_val_acc': best_val_acc,
        'test_acc': te_acc,
        'class_names': class_names,
    }
    with open(os.path.join(args.save_dir, f'record_{tag}_{ts}.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print(f'\n✅ 训练完成。最优验证准确率={best_val_acc:.4f}，测试准确率={te_acc:.4f}')
    print(f'   权重: {ckpt_path}')
    print(f'   类别映射: {names_path}')


if __name__ == '__main__':
    main()