"""Fine-tune FELA-PdM on clean + noisy CWRU data.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from data_loader import load_signal, make_windows
from model_runner import MODEL_DIR, get_model   # also puts fela-pdm on sys.path
from modeling import preprocess_cwru

SIZES = {"007": 0, "014": 1, "021": 2}
TYPES = {"IR": 0, "B": 1, "OR": 2}
MODES = ("pink", "impulse", "pink_impulse")
OUT_PATH = MODEL_DIR / "cwru_noisy_finetuned.pt"


def label_from_name(stem):
    """'Normal_1' -> 0, 'IR007_0' -> 1, 'B007_0' -> 2, 'OR007_0' -> 3, 'IR014_0' -> 4 ..."""
    prefix = stem.split("_")[0]
    if prefix == "Normal":
        return 0
    return 1 + 3 * SIZES[prefix[-3:]] + TYPES[prefix[:-3]]


def load_split(dirs, loads):
    """Windows of every file in dirs whose load number (the _N in the name) is in loads."""
    X, y = [], []
    for d in dirs:
        for f in sorted(Path(d).glob("*.mat")):
            if int(f.stem.split("_")[1]) not in loads:
                continue
            for w in make_windows(load_signal(f)):
                X.append(preprocess_cwru(w))
                y.append(label_from_name(f.stem))
    return torch.cat(X), torch.tensor(y)


@torch.no_grad()
def evaluate(model, X, y, name):
    model.eval()
    preds = torch.cat([model(X[i:i + 256], task="cls").argmax(-1)
                       for i in range(0, len(X), 256)])
    acc = (preds == y).float().mean().item()
    healthy, faulty = y == 0, y != 0
    false_alarm = (preds[healthy] != 0).float().mean().item()   # healthy called faulty
    missed = (preds[faulty] == 0).float().mean().item()         # fault called healthy
    print(f"{name:10s} acc {acc:.3f} | false alarm {false_alarm:.3f} | missed fault {missed:.3f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--full", action="store_true", help="unfreeze the whole model")
    args = ap.parse_args()
    lr = args.lr or (1e-4 if args.full else 1e-3)

    train_dirs = ["data/cwru"] + [f"data/cwru_noisy_train/{m}/{s}"
                                  for m in MODES for s in ("S1", "S2", "S3")]
    # split by LOAD (file), never by window: windows overlap 50%
    Xtr, ytr = load_split(train_dirs, loads={0, 1, 2})
    Xva, yva = load_split(train_dirs, loads={3})
    test_dirs = ["data/cwru"] + [f"data/cwru_noisy_test/{m}/S4" for m in MODES]
    Xte, yte = load_split(test_dirs, loads={0, 1, 2, 3})
    print(f"train {len(Xtr)}, val {len(Xva)}, test {len(Xte)} windows")

    model = get_model()
    print("--- BEFORE fine-tuning ---")
    evaluate(model, Xva, yva, "val")
    evaluate(model, Xte, yte, "test S4")

    for p in model.parameters():
        p.requires_grad = args.full
    for p in model.cls_head.parameters():
        p.requires_grad = True

    # Normal has only 4 files vs 36 fault files -> weight classes inversely to frequency
    counts = torch.bincount(ytr, minlength=10).float().clamp(min=1)
    weights = counts.sum() / (10 * counts)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = loss_fn(model(Xtr[idx], task="cls"), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, Xva, yva, f"epoch {epoch}")
        if acc > best:   # keep the best epoch on validation
            best = acc
            torch.save({"cfg": asdict(model.cfg), "model": model.state_dict()}, OUT_PATH)

    print("--- AFTER fine-tuning (best epoch) ---")
    model.load_state_dict(torch.load(OUT_PATH)["model"])
    evaluate(model, Xva, yva, "val")
    evaluate(model, Xte, yte, "test S4")


if __name__ == "__main__":
    main()