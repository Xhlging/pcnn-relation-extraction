#!/usr/bin/env python3
"""加载训练好的 PCNN 模型对测试集进行预测"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ─── Paths ──────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
DATA_ROOT = BASE_DIR / "SemEval"
W2V_PATH = DATA_ROOT / "train/npy/w2v.npy"
MODEL_PATH = BASE_DIR / "models" / "best_model.pt"
OUTPUT_PATH = BASE_DIR / "models" / "pred.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Config (must match training) ──────────────────────────────────────────

class DefaultConfig:
    def __init__(self):
        self.max_len = 98
        self.limit = 50
        self.vocab_size = 22315
        self.rel_num = 19
        self.word_dim = 50
        self.pos_dim = 50
        self.pos_size = self.limit * 2 + 2
        self.drop_out = 0.5
        self.cnn_drop_out = 0.3
        self.filters_num = 128
        self.lexical_out = 300
        self.sentence_out = 300
        self.hidden_size = 100
        self.num_workers = 0


opt = DefaultConfig()


# ─── Dataset (same as training) ────────────────────────────────────────────

class SemEvalDataset(Dataset):
    def __init__(self, root_path: Path, split: str):
        split_dir = Path(root_path) / split / "npy"
        self.word_feature = np.load(split_dir / "word_feature.npy").astype(np.int64)
        self.lexical_feature = np.load(split_dir / "lexical_feature.npy").astype(np.int64)
        self.left_pf = np.load(split_dir / "left_pf.npy").astype(np.int64)
        self.right_pf = np.load(split_dir / "right_pf.npy").astype(np.int64)

    def __len__(self):
        return len(self.word_feature)

    def __getitem__(self, idx):
        return {
            "lexical_feature": torch.tensor(self.lexical_feature[idx], dtype=torch.long),
            "word_feature": torch.tensor(self.word_feature[idx], dtype=torch.long),
            "left_pf": torch.tensor(self.left_pf[idx], dtype=torch.long),
            "right_pf": torch.tensor(self.right_pf[idx], dtype=torch.long),
        }


# ─── PCNN Model ────────────────────────────────────────────────────────────

class PCNN(nn.Module):
    def __init__(self, opt: DefaultConfig):
        super().__init__()
        self.opt = opt

        pretrained = np.load(str(W2V_PATH)).astype(np.float32)
        self.word_embs = nn.Embedding(opt.vocab_size, opt.word_dim)
        self.word_embs.weight.data.copy_(torch.from_numpy(pretrained))
        self.word_embs.weight.requires_grad = False

        self.pos1_embs = nn.Embedding(opt.pos_size + 1, opt.pos_dim)
        self.pos2_embs = nn.Embedding(opt.pos_size + 1, opt.pos_dim)
        self.lexical_fc = nn.Linear(6 * opt.word_dim, opt.lexical_out)

        embed_dim = opt.word_dim + 2 * opt.pos_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, opt.filters_num, kernel_size=(3, embed_dim), padding=(1, 0)),
            nn.ReLU(),
            nn.Dropout2d(opt.cnn_drop_out),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(opt.filters_num, opt.filters_num, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Dropout2d(opt.cnn_drop_out),
            nn.AdaptiveMaxPool2d((1, 1)),
        )

        self.sentence_fc = nn.Linear(opt.filters_num, opt.sentence_out)
        self.lexical_norm = nn.LayerNorm(opt.lexical_out)
        self.sentence_norm = nn.LayerNorm(opt.sentence_out)
        self.dropout = nn.Dropout(opt.drop_out)
        self.classifier = nn.Sequential(
            nn.Linear(opt.lexical_out + opt.sentence_out, opt.hidden_size),
            nn.Tanh(),
            nn.Dropout(opt.drop_out),
            nn.Linear(opt.hidden_size, opt.rel_num),
        )

    def forward(self, lexical_feature, word_feature, left_pf, right_pf):
        lexical_feature = lexical_feature.long()
        word_feature = word_feature.long()
        left_pf = left_pf.long()
        right_pf = right_pf.long()

        lexical_repr = self.word_embs(lexical_feature).reshape(lexical_feature.size(0), -1)
        lexical_repr = torch.tanh(self.lexical_fc(lexical_repr))
        lexical_repr = self.lexical_norm(lexical_repr)

        sentence_repr = torch.cat(
            [self.pos1_embs(left_pf), self.pos2_embs(right_pf), self.word_embs(word_feature)], dim=-1
        )
        sentence_repr = sentence_repr.unsqueeze(1)
        sentence_repr = self.encoder(sentence_repr).flatten(start_dim=1)
        sentence_repr = torch.tanh(self.sentence_fc(sentence_repr))
        sentence_repr = self.sentence_norm(sentence_repr)

        features = torch.cat([lexical_repr, sentence_repr], dim=1)
        features = self.dropout(features)
        return self.classifier(features)


# ─── Predict ────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, dataloader):
    model.eval()
    predictions = []
    for batch in dataloader:
        logits = model(
            batch["lexical_feature"].to(device),
            batch["word_feature"].to(device),
            batch["left_pf"].to(device),
            batch["right_pf"].to(device),
        )
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return predictions


# ─── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not MODEL_PATH.exists():
        print(f"错误: 模型文件不存在 - {MODEL_PATH}")
        print("请先运行训练脚本: python train_pcnn.py")
        sys.exit(1)

    print(f"设备: {device}")
    print(f"模型: {MODEL_PATH}")
    print(f"数据: {DATA_ROOT}")

    # Build dataset & loader
    dataset = SemEvalDataset(DATA_ROOT, "test")
    loader = DataLoader(dataset, batch_size=200, shuffle=False)

    # Load model
    net = PCNN(opt).to(device)
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    print(f"模型加载完成 ({len(dataset)} 条测试数据)")

    # Predict
    pred = predict(net, loader)

    # Save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for value in pred:
            f.write(f"{value}\n")

    # Load relation mapping
    rel_path = DATA_ROOT / "relation2id.txt"
    id2rel = {}
    if rel_path.exists():
        id2rel = {int(k): v for k, v in
                  [line.strip().split(maxsplit=1) for line in open(rel_path)]}

    print(f"\n预测完成: {len(pred)} 条")
    print(f"保存至: {OUTPUT_PATH}")
    print(f"\n前 10 条预测结果:")
    for i, p in enumerate(pred[:10]):
        label = id2rel.get(p, str(p))
        print(f"  {i+1:>2}. 类别 {p} ({label})")
