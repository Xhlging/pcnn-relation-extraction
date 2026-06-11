# PCNN 关系抽取
## 项目结构
```
.
├── SemEval/                    # 数据目录（预处理后的 npy 文件）
├── models/
│   ├── best_model.pt           # 训练好的模型权重
│   ├── history.json            # 训练历史指标
│   └── pred.txt                # 测试集预测结果
├── semeval.py                  # 数据预处理模块（SEMData / SEMLoad）
├── train_pcnn.py               # 训练脚本
├── predict.py                  # 预测脚本——加载模型进行预测
├── plot_training.py            # 训练曲线绘图脚本
├── loss_curve.png              # 训练曲线图
└── README.md                   # 本文件
```


## 训练

```bash
cd dataset
python train_pcnn.py
```

训练过程中会自动：

1. 加载 SemEval 预处理数据（train 8000 / dev 1200 / test 1517）
2. 按类别分布计算加权损失，缓解类别不平衡
3. 前 2 轮冻结词向量，第 3 轮开始解冻 fine-tune
4. 使用 CosineAnnealingLR 学习率衰减（T_max=30）
5. 每轮保存 dev_f1 最优的 checkpoint
6. 连续 12 轮 dev_f1 无提升则早停
7. 训练结束后对测试集进行预测，保存结果

训练指标保存至 `models/history.json`。

### 训练曲线

![Loss & F1 Curve](loss_curve.png)

**训练结果**

| 指标 | 值 |
|------|-----|
| 最佳 dev_f1 | **0.7208**（epoch 56） |
| 最终 train_f1 | 0.8184 |
| 最终 loss | 0.3416 |
| 测试集预测 | 1517 条 |

## 预测

### 方式一：使用预测脚本

```bash
cd dataset
python predict.py
```

脚本会自动加载 `models/best_model.pt`，对测试集进行推理，输出格式为每行一个类别 ID（0-18）：

```
14
17
11
...
```

结果保存至 `models/pred.txt`。

### 方式二：在自己的代码中加载模型

```python
import torch
from predict import PCNN, SemEvalDataset, DefaultConfig
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型
opt = DefaultConfig()
net = PCNN(opt).to(device)
net.load_state_dict(torch.load("models/best_model.pt",
                                map_location=device, weights_only=True))
net.eval()

# 加载数据
dataset = SemEvalDataset("SemEval", "test")
loader = DataLoader(dataset, batch_size=200, shuffle=False)

# 预测
@torch.no_grad()
def predict(net, loader):
    preds = []
    for batch in loader:
        logits = net(
            batch["lexical_feature"].to(device),
            batch["word_feature"].to(device),
            batch["left_pf"].to(device),
            batch["right_pf"].to(device),
        )
        preds.extend(logits.argmax(dim=1).cpu().tolist())
    return preds

predictions = predict(net, loader)
print(predictions[:10])
```

## 关系类别映射

| ID | 关系 |
|----|------|
| 0 | Cause-Effect(e1,e2) |
| 1 | Cause-Effect(e2,e1) |
| 2 | Component-Whole(e1,e2) |
| 3 | Component-Whole(e2,e1) |
| 4 | Content-Container(e1,e2) |
| 5 | Content-Container(e2,e1) |
| 6 | Entity-Destination(e1,e2) |
| 7 | Entity-Destination(e2,e1) |
| 8 | Entity-Origin(e1,e2) |
| 9 | Entity-Origin(e2,e1) |
| 10 | Instrument-Agency(e1,e2) |
| 11 | Instrument-Agency(e2,e1) |
| 12 | Member-Collection(e1,e2) |
| 13 | Member-Collection(e2,e1) |
| 14 | Message-Topic(e1,e2) |
| 15 | Message-Topic(e2,e1) |
| 16 | Product-Producer(e1,e2) |
| 17 | Product-Producer(e2,e1) |
| 18 | Other |

## 模型架构

```
输入:
  - lexical_feature: (batch, 6)    → 实体及上下文词索引
  - word_feature:   (batch, 98)    → 句子词索引
  - left_pf:        (batch, 98)    → 到实体1的相对位置
  - right_pf:       (batch, 98)    → 到实体2的相对位置

词汇特征分支:
  6个词 → Embedding(50d) → Linear(300d) → Tanh → LayerNorm

句子特征分支:
  句子词嵌入 (50d) + 位置嵌入 (50d×2) → Conv2D(128) → Dropout → MaxPool
                                       → Conv2D(128) → Dropout → AdaptiveMaxPool
                                       → Linear(300d) → Tanh → LayerNorm

分类器:
  拼接(300+300) → Dropout → Linear(100) → Tanh → Dropout → Linear(19)
```
