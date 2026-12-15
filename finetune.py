"""Fine-tune FELA-PdM on clean + noisy CWRU data."""
import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from data_loader import load_signal, make_windows
from model_runner import MODEL_DIR  # also puts fela-pdm on sys.path
from modeling import load_model, preprocess_cwru

SIZES = {"007": 0, "014": 1, "021": 2}
TYPES = {"IR": 0, "B": 1, "OR": 2}
MODES = ("pink", "impulse", "pink_impulse")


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
    return torch.cat(X), torch.tensor(y, dtype=torch.long)


@torch.no_grad()
def evaluate(model, X, y, name, device):
    model.eval()
    preds = torch.cat([
        model(X[i:i + 256].to(device), task="cls").argmax(-1).cpu()
        for i in range(0, len(X), 256)
    ])
    acc = (preds == y).float().mean().item()
    healthy, faulty = y == 0, y != 0
    false_alarm = (preds[healthy] != 0).float().mean().item()
    missed = (preds[faulty] == 0).float().mean().item()
    print(f"{name:14s} acc {acc:.3f} | false alarm {false_alarm:.3f} | missed fault {missed:.3f}", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--full", action="store_true", help="unfreeze the whole model")
    ap.add_argument("--out", type=Path, default=None, help="output .pt path")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr or (1e-4 if args.full else 1e-3)
    out_path = args.out or (
        MODEL_DIR / ("cwru_noisy_finetuned_full.pt" if args.full else "cwru_noisy_finetuned.pt")
    )

    noisy_train_dirs = [f"data/cwru_noisy_train/{m}/{s}" for m in MODES for s in ("S1", "S2", "S3")]
    train_dirs = ["data/cwru"] + noisy_train_dirs
    test_s4_dirs = [f"data/cwru_noisy_test/{m}/S4" for m in MODES]

    # split by LOAD (file), never by window: windows overlap 50%
    Xtr, ytr = load_split(train_dirs, loads={0, 1, 2})
    Xva_clean, yva_clean = load_split(["data/cwru"], loads={3})
    Xva_noisy, yva_noisy = load_split(noisy_train_dirs, loads={3})
    Xte, yte = load_split(test_s4_dirs, loads={3})

    print(
        f"device: {device} | mode: {'full' if args.full else 'head'} | lr: {lr}\n"
        f"train {len(Xtr)}, val_clean {len(Xva_clean)}, val_noisy {len(Xva_noisy)}, test_S4(load3) {len(Xte)}",
        flush=True,
    )

    # Always start from original pre-trained weights, never from an older .pt
    model = load_model(str(MODEL_DIR), variant="cwru").to(device)
    print("--- BEFORE fine-tuning ---", flush=True)
    evaluate(model, Xva_clean, yva_clean, "val clean", device)
    evaluate(model, Xva_noisy, yva_noisy, "val noisy", device)
    evaluate(model, Xte, yte, "test S4", device)

    for p in model.parameters():
        p.requires_grad = args.full
    for p in model.cls_head.parameters():
        p.requires_grad = True

    # Balance all 10 classes by inverse window frequency
    counts = torch.bincount(ytr, minlength=10).float().clamp(min=1)
    weights = (counts.sum() / (10 * counts)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    best = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            loss = loss_fn(model(xb, task="cls"), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        dt = time.time() - t0
        acc_clean = evaluate(model, Xva_clean, yva_clean, f"ep{epoch:02d} clean", device)
        acc_noisy = evaluate(model, Xva_noisy, yva_noisy, f"ep{epoch:02d} noisy", device)
        score = 0.5 * acc_clean + 0.5 * acc_noisy
        print(f"    -> avg={score:.3f} ({dt:.1f}s)", flush=True)
        if score > best:
            best = score
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save({"cfg": asdict(model.cfg), "model": state}, out_path)

    print(f"--- AFTER fine-tuning (best -> {out_path.name}) ---", flush=True)
    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    evaluate(model, Xva_clean, yva_clean, "val clean", device)
    evaluate(model, Xva_noisy, yva_noisy, "val noisy", device)
    evaluate(model, Xte, yte, "test S4", device)


if __name__ == "__main__":
    main()
