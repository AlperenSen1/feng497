"""Model işi: FELA-PdM modelini yükler ve her pencere için sınıf tahmini alır."""
import sys
from functools import cache
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parent / "fela-pdm"
sys.path.insert(0, str(MODEL_DIR))
from modeling import load_model, preprocess_cwru

BATCH = 64          # modele aynı anda verilen pencere sayısı


@cache
def get_model():
    """Modeli ilk çağrıda yükler, sonraki çağrılarda aynı modeli döndürür."""
    return load_model(str(MODEL_DIR), variant="cwru")


def predict_windows(model, windows):
    """Her pencere için modelin seçtiği sınıf numarasını döndürür."""
    preds = []
    with torch.no_grad():
        for i in range(0, len(windows), BATCH):
            chunk = windows[i : i + BATCH]
            batch = torch.cat([preprocess_cwru(w) for w in chunk], dim=0)
            logits = model(batch, task="cls")
            preds.append(logits.argmax(dim=-1))
    return torch.cat(preds)
