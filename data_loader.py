"""Veri işi: .mat dosyasından titreşim sinyalini okur ve pencerelere böler."""
import numpy as np
import scipy.io as sio

WINDOW = 2048       # modelin beklediği pencere uzunluğu (örnek sayısı)
STRIDE = 1024       # eğitimdeki gibi %50 örtüşme


def load_signal(path):
    """.mat dosyasından sürücü ucu (DE) titreşim sinyalini okur."""
    mat = sio.loadmat(path)
    keys = [k for k in mat if k.endswith("DE_time")]
    if not keys:
        raise SystemExit(f"{path}: 'DE_time' sinyali bulunamadı.")
    return mat[keys[0]].ravel().astype(np.float32)


def make_windows(signal):
    """Uzun sinyali WINDOW uzunluğunda, STRIDE kaydırmalı pencerelere böler."""
    if len(signal) < WINDOW:
        raise SystemExit(
            f"Sinyal çok kısa: {len(signal)} örnek, en az {WINDOW} gerekli."
        )
    starts = range(0, len(signal) - WINDOW + 1, STRIDE)
    return [signal[s : s + WINDOW] for s in starts]
