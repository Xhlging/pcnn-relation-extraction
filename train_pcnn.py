# -*- coding: utf-8 -*-
"""PCNN 关系抽取训练脚本（PyTorch 优化版）"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ─── Data Path ───────────────────────────────────────────────────────────────

DATA_ROOT = Path(__file__).parent / "SemEval"
W2V_PATH = DATA_ROOT / "train/npy/w2v.npy"
SAVE_DIR = Path("./models")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

print("DATA_ROOT:", DATA_ROOT.resolve())
print("W2V_PATH:", W2V_PATH.resolve())
print("SAVE_DIR:", SAVE_DIR.resolve())


# ─── Config ──────────────────────────────────────────────────────────────────

class DefaultConfig:
    def __init__(self):
        self.load_pretrain_model = False
        self.pretrain_model_path = SAVE_DIR / "best_model.pt"

        self.batch_size = 200
        self.max_len = 98
        self.limit = 50

        self.vocab_size = 22315
        self.rel_num = 19
        self.word_dim = 50
        self.pos_dim = 50
        self.pos_size = self.limit * 2 + 2

        self.num_epochs = 60
        self.drop_out = 0.5
        self.cnn_drop_out = 0.3
        self.lr = 5e-4
        self.lr_min = 1e-6
        self.weight_decay = 1e-5
        self.grad_max_norm = 3.0
        self.filters_num = 128
        self.lexical_out = 300
        self.sentence_out = 300
        self.hidden_size = 100
        self.num_workers = 2 if torch.cuda.is_available() else 0
        self.unfreeze_emb_epoch = 3
        self.early_stop_patience = 12
        self.t_max = 30


opt = DefaultConfig()


# ─── Dataset ─────────────────────────────────────────────────────────────────

class SemEvalDataset(Dataset):
    def __init__(self, root_path: Path, split: str):
        split_dir = Path(root_path) / split / "npy"
        self.word_feature = np.load(split_dir / "word_feature.npy").astype(np.int64)
        self.lexical_feature = np.load(split_dir / "lexical_feature.npy").astype(np.int64)
        self.left_pf = np.load(split_dir / "left_pf.npy").astype(np.int64)
        self.right_pf = np.load(split_dir / "right_pf.npy").astype(np.int64)

        labels_path = split_dir / "labels.npy"
        if labels_path.exists():
            self.labels = np.load(labels_path).astype(np.int64)
        else:
            self.labels = np.zeros(len(self.word_feature), dtype=np.int64)

        assert self.lexical_feature.shape[1] == 6
        assert self.word_feature.shape[1] == 98
        assert self.left_pf.shape[1] == 98
        assert self.right_pf.shape[1] == 98

    def __len__(self):
        return len(self.word_feature)

    def __getitem__(self, idx):
        return {
            "lexical_feature": torch.tensor(self.lexical_feature[idx], dtype=torch.long),
            "word_feature": torch.tensor(self.word_feature[idx], dtype=torch.long),
            "left_pf": torch.tensor(self.left_pf[idx], dtype=torch.long),
            "right_pf": torch.tensor(self.right_pf[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def build_dataloader(root_path: Path, split: str, batch_size: int, shuffle: bool):
    dataset = SemEvalDataset(root_path, split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=opt.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# ─── PCNN Model ──────────────────────────────────────────────────────────────

class PCNN(nn.Module):
    def __init__(self, opt: DefaultConfig):
        super().__init__()
        self.opt = opt

        pretrained = np.load(W2V_PATH).astype(np.float32)
        self.word_embs = nn.Embedding(self.opt.vocab_size, self.opt.word_dim)
        self.word_embs.weight.data.copy_(torch.from_numpy(pretrained))
        self.word_embs.weight.requires_grad = False

        self.pos1_embs = nn.Embedding(self.opt.pos_size + 1, self.opt.pos_dim)
        self.pos2_embs = nn.Embedding(self.opt.pos_size + 1, self.opt.pos_dim)
        self.lexical_fc = nn.Linear(6 * self.opt.word_dim, self.opt.lexical_out)

        embed_dim = self.opt.word_dim + 2 * self.opt.pos_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, self.opt.filters_num, kernel_size=(3, embed_dim), padding=(1, 0)),
            nn.ReLU(),
            nn.Dropout2d(self.opt.cnn_drop_out),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(self.opt.filters_num, self.opt.filters_num, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Dropout2d(self.opt.cnn_drop_out),
            nn.AdaptiveMaxPool2d((1, 1)),
        )

        self.sentence_fc = nn.Linear(self.opt.filters_num, self.opt.sentence_out)
        self.lexical_norm = nn.LayerNorm(self.opt.lexical_out)
        self.sentence_norm = nn.LayerNorm(self.opt.sentence_out)
        self.dropout = nn.Dropout(self.opt.drop_out)
        self.classifier = nn.Sequential(
            nn.Linear(self.opt.lexical_out + self.opt.sentence_out, self.opt.hidden_size),
            nn.Tanh(),
            nn.Dropout(self.opt.drop_out),
            nn.Linear(self.opt.hidden_size, self.opt.rel_num),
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
            [
                self.pos1_embs(left_pf),
                self.pos2_embs(right_pf),
                self.word_embs(word_feature),
            ],
            dim=-1,
        )
        sentence_repr = sentence_repr.unsqueeze(1)
        sentence_repr = self.encoder(sentence_repr).flatten(start_dim=1)
        sentence_repr = torch.tanh(self.sentence_fc(sentence_repr))
        sentence_repr = self.sentence_norm(sentence_repr)

        features = torch.cat([lexical_repr, sentence_repr], dim=1)
        features = self.dropout(features)
        return self.classifier(features)


# ─── Train / Eval ────────────────────────────────────────────────────────────

def evaluate(model, dataloader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            logits = model(
                batch["lexical_feature"].to(device),
                batch["word_feature"].to(device),
                batch["left_pf"].to(device),
                batch["right_pf"].to(device),
            )
            preds = logits.argmax(dim=1).cpu().numpy()
            labels = batch["label"].cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    return f1_score(all_labels, all_preds, average="micro")


def train_model(model, train_loader, dev_loader, optimizer, criterion, scheduler, num_epochs):
    best_f1 = -1.0
    best_path = Path(opt.pretrain_model_path)
    no_improve = 0
    history = []  # track metrics per epoch

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        train_preds = []
        train_labels = []

        # Unfreeze word embeddings after a few epochs
        if epoch == opt.unfreeze_emb_epoch:
            model.word_embs.weight.requires_grad = True
            print("  -> Unfrozen word embeddings for fine-tuning")

        current_lr = optimizer.param_groups[0]["lr"]

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            labels = batch["label"].to(device)
            logits = model(
                batch["lexical_feature"].to(device),
                batch["word_feature"].to(device),
                batch["left_pf"].to(device),
                batch["right_pf"].to(device),
            )
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_max_norm)
            optimizer.step()

            running_loss += loss.item()
            train_preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
            train_labels.extend(labels.detach().cpu().tolist())

            if step % 20 == 0 or step == len(train_loader):
                avg_loss = running_loss / step
                print(
                    f"Epoch {epoch:02d} | Step {step:03d}/{len(train_loader):03d} | "
                    f"Loss {avg_loss:.4f} | LR {current_lr:.2e}"
                )

        avg_epoch_loss = running_loss / len(train_loader)
        train_f1 = f1_score(train_labels, train_preds, average="micro")
        dev_f1 = evaluate(model, dev_loader)
        scheduler.step()
        history.append({
            "epoch": epoch,
            "loss": round(avg_epoch_loss, 4),
            "train_f1": round(train_f1, 4),
            "dev_f1": round(dev_f1, 4),
            "lr": current_lr,
        })
        print(f"Epoch {epoch:02d} finished | train_f1={train_f1:.4f} | dev_f1={dev_f1:.4f} | LR {current_lr:.2e}")

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            torch.save(model.state_dict(), best_path)
            no_improve = 0
            print(f"  -> Saved best checkpoint (dev_f1={best_f1:.4f})")
        else:
            no_improve += 1
            print(f"  -> No improvement for {no_improve} epoch(s)")

        if no_improve >= opt.early_stop_patience:
            print(f"Early stopping triggered after {epoch} epochs")
            break

    # save training history
    history_path = best_path.parent / "history.json"
    import json
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")

    return best_path


def predict(model, dataloader):
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            logits = model(
                batch["lexical_feature"].to(device),
                batch["word_feature"].to(device),
                batch["left_pf"].to(device),
                batch["right_pf"].to(device),
            )
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    return predictions


def compute_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes)
    # avoid division by zero
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # DataLoaders
    train_loader = build_dataloader(DATA_ROOT, "train", opt.batch_size, shuffle=True)
    dev_loader = build_dataloader(DATA_ROOT, "dev", opt.batch_size, shuffle=False)
    test_loader = build_dataloader(DATA_ROOT, "test", opt.batch_size, shuffle=False)

    print(f"train size: {len(train_loader.dataset)}")
    print(f"dev size:   {len(dev_loader.dataset)}")
    print(f"test size:  {len(test_loader.dataset)}")

    # Class weights for imbalanced data
    class_weights = compute_class_weights(
        train_loader.dataset.labels, opt.rel_num
    ).to(device)

    # Model
    net = PCNN(opt).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opt.t_max, eta_min=opt.lr_min
    )

    print(f"\nClass weights: {class_weights.cpu().numpy().round(3)}")

    if opt.load_pretrain_model:
        checkpoint_path = Path(opt.pretrain_model_path)
        if checkpoint_path.exists():
            net.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print(f"Loaded checkpoint from {checkpoint_path}")

    # Train
    print("\n===== Training =====")
    best_checkpoint = train_model(net, train_loader, dev_loader, optimizer, criterion, scheduler, opt.num_epochs)

    # Load best checkpoint and predict
    print(f"\n===== Predicting =====")
    net.load_state_dict(torch.load(best_checkpoint, map_location=device))
    pred = predict(net, test_loader)

    # Save predictions
    pred_path = SAVE_DIR / "pred.txt"
    with open(pred_path, "w", encoding="utf-8") as f:
        for value in pred:
            f.write(f"{value}\n")

    print(f"Prediction count: {len(pred)}")
    print(f"First 10 predictions: {pred[:10]}")
    print(f"Predictions saved to {pred_path.resolve()}")
