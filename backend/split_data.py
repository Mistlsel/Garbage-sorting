import os
import shutil
import random
from pathlib import Path

# 类别名称（必须与 data/ 下的文件夹名完全一致）
CLASSES = ['Battery', 'Cardboard', 'Food Organics', 'Paper', 'Plastic', 'Vegetation']

# 划分比例
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 随机种子（保证每次划分结果一致）
RANDOM_SEED = 42

def split_data(data_dir='data', output_dir='splits', seed=RANDOM_SEED):
    random.seed(seed)
    
    # 清空旧的划分结果（如果存在）
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    stats = {'train': 0, 'val': 0, 'test': 0}
    
    for cls in CLASSES:
        cls_path = os.path.join(data_dir, cls)
        
        if not os.path.exists(cls_path):
            print(f"️ 警告：类别文件夹不存在 -> {cls_path}")
            continue
        
        # 获取该类别下所有图片文件
        images = [f for f in os.listdir(cls_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        
        if len(images) == 0:
            print(f"️ 警告：类别 {cls} 中没有找到图片文件")
            continue
        
        # 随机打乱
        random.shuffle(images)
        
        # 计算划分数量
        n_total = len(images)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)
        # 剩余全部给 test（避免四舍五入丢样本）
        
        splits = {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:]
        }
        
        # 复制到目标目录
        for split_name, file_list in splits.items():
            dest_dir = os.path.join(output_dir, split_name, cls)
            os.makedirs(dest_dir, exist_ok=True)
            
            for fname in file_list:
                src = os.path.join(cls_path, fname)
                dst = os.path.join(dest_dir, fname)
                shutil.copy2(src, dst)
            
            stats[split_name] += len(file_list)
            print(f"  {cls} → {split_name}: {len(file_list)} 张")
    
    print(f"\n 数据划分完成！")
    print(f"   训练集: {stats['train']} 张")
    print(f"   验证集: {stats['val']} 张")
    print(f"   测试集: {stats['test']} 张")
    print(f"   总计:   {sum(stats.values())} 张")
    print(f"   输出目录: {os.path.abspath(output_dir)}")

if __name__ == '__main__':
    split_data()