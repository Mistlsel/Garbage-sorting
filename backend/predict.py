"""
推理模块
加载训练好的模型，对单张图片进行分类预测
"""
import os
import json
import torch
from torchvision import transforms
from PIL import Image

from backend.models import get_resnet18

# 类别信息映射（key 必须与 data/ 下的文件夹名完全一致）
# 注意：这里只负责"类别名 -> 展示信息"，不负责索引顺序
CLASS_INFO = {
    'Plastic': {
        'name': '塑料制品',
        'type': '可回收物',
        'tip': '请倒空瓶内液体，压扁后投入可回收物垃圾桶。'
    },
    'Cardboard': {
        'name': '废纸箱',
        'type': '可回收物',
        'tip': '请保持干燥，压平后投入可回收物垃圾桶。'
    },
    'Food Organics': {
        'name': '厨余垃圾',
        'type': '厨余垃圾',
        'tip': '请沥干水分后投入厨余垃圾桶。'
    },
    'Paper': {
        'name': '用过的纸巾',
        'type': '其他垃圾',
        'tip': '纸巾遇水即溶且常带有污渍，不可回收，请投入其他垃圾桶。'
    },
    'Vegetation': {
        'name': '果皮/植物',
        'type': '厨余垃圾',
        'tip': '请沥干水分后投入厨余垃圾桶。'
    },
    'Battery': {
        'name': '废电池',
        'type': '有害垃圾',
        'tip': '请轻放，避免电池破损漏液，投入有害垃圾桶。'
    }
}

# ImageNet 标准化参数（必须与训练时一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class GarbagePredictor:
    def __init__(self,
                 model_path='models/best_model_resnet18.pth',
                 class_names_path='models/class_names.json'):
        # 自动选择 GPU 或 CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 先加载 checkpoint，从中读取架构和类别信息
        ckpt = torch.load(model_path, map_location=self.device)

        # 根据权重里记录的架构信息构建对应模型（避免结构不匹配报错）
        arch = ckpt.get('arch', 'resnet18')
        if arch == 'baseline':
            from backend.models import get_baseline_cnn
            self.model = get_baseline_cnn(num_classes=len(CLASS_INFO))
            print('⚠️ 检测到基线 CNN 权重，使用 LightweightCNN 结构')
        else:
            self.model = get_resnet18(num_classes=len(CLASS_INFO))
            print('✅ 检测到 ResNet18 权重')

        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()  # 评估模式，关闭 Dropout 和 BatchNorm 更新

        # 类别映射优先从 checkpoint 内读取，其次读 json 文件
        if 'class_names' in ckpt:
            self.classes = ckpt['class_names']
            print(f'✅ 从权重文件读取类别映射: {self.classes}')
        elif os.path.exists(class_names_path):
            with open(class_names_path, 'r', encoding='utf-8') as f:
                self.classes = json.load(f)
            print(f'✅ 从 json 读取类别映射: {self.classes}')
        else:
            self.classes = sorted(CLASS_INFO.keys())
            print(f'⚠️ 未找到映射文件，使用字母序兜底: {self.classes}')

        # 预处理管线（与 dataset.py 的 base_transform 保持一致）
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    def predict(self, image: Image.Image):
        """
        对单张 PIL 图片进行预测
        返回: dict，包含 class_key / info / confidence / top3
        """
        # 确保是 RGB 三通道（处理灰度图或带透明通道的 PNG）
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # 预处理并增加 batch 维度
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():  # 推理不计算梯度
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, pred_idx = torch.max(probabilities, 1)

        pred_class = self.classes[pred_idx.item()]
        conf_score = confidence.item()

        # 取 Top-3 预测结果，供前端画概率图
        top3_prob, top3_idx = torch.topk(probabilities[0], 3)
        top3_results = [(self.classes[idx.item()], prob.item())
                        for idx, prob in zip(top3_idx, top3_prob)]

        return {
            'class_key': pred_class,
            'info': CLASS_INFO[pred_class],
            'confidence': conf_score,
            'top3': top3_results
        }