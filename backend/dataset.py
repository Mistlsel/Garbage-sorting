"""数据加载与预处理"""
import os
import torch
from torchvision import datasets, transforms

# 类别名称（与 data/ 和 splits/ 下的子文件夹名一致）
CLASSES = ['Battery', 'Cardboard', 'Food Organics', 'Paper', 'Plastic', 'Vegetation']

# 验证集 / 测试集预处理
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 训练集预处理（加入数据增强）
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def get_dataloaders(data_dir='splits', batch_size=32, num_workers=2):
    """
    从 data_dir 加载已划分好的数据。
    需要先运行 backend/split_data.py 生成 splits/ 目录。

    返回: train_loader, val_loader, test_loader
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    for d in [train_dir, val_dir, test_dir]:
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"目录 {d} 不存在！请先运行: python -m backend.split_data"
            )

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=base_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=base_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    print(f'数据加载完成：')
    print(f'  训练集: {len(train_dataset)} 张, {len(train_loader)} 个 batch')
    print(f'  验证集: {len(val_dataset)} 张, {len(val_loader)} 个 batch')
    print(f'  测试集: {len(test_dataset)} 张, {len(test_loader)} 个 batch')
    print(f'  类别映射: {train_dataset.class_to_idx}')

    return train_loader, val_loader, test_loader