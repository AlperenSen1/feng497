"""FENG 497 - CWRU gürültü üretici.

Temiz .mat dosyalarındaki sürücü ucu (DE_time) titreşim kaydına gürültü ekler ve
yeni .mat dosyaları yazar. Orijinal dosyalar değişmez.

Gürültü türleri:
    pink          pembe gürültü (1/f): makine ve fan uğultusu
    impulse       darbe gürültüsü (Bernoulli-Gauss): ani şok / pres vuruşları
    pink+impulse  ikisi birlikte

Kullanım (proje klasöründe):
    .venv\\Scripts\\python.exe noise_generator.py
    .venv\\Scripts\\python.exe noise_generator.py --mode pink --scenario S2

Çıktı: data/cwru_noisy/<tür>/<senaryo>/<aynı dosya adı>.mat
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.io as sio

# --- Ayarlar -----------------------------------------------------------------

VALID_MODES = ("pink", "impulse", "pink+impulse")

# Senaryolar hafiften ağıra sıralıdır.
#   snr_pink_db   : sinyal / pembe gürültü oranı (dB), yalnız pembe gürültüyü belirler
#   impulse_prob  : her örnekte darbe olma olasılığı
#   impulse_scale : darbe büyüklüğü (sinyalin standart sapmasının katı)
SCENARIOS = {
    "S1": {
        "name": "Hafif Atölye",
        "snr_pink_db": 15.0,
        "impulse_prob": 0.002,
        "impulse_scale": 2.5,
    },
    "S2": {
        "name": "Standart Üretim Hattı",
        "snr_pink_db": 8.0,
        "impulse_prob": 0.005,
        "impulse_scale": 3.5,
    },
    "S3": {
        "name": "Ağır Sanayi / Pres Yanı",
        "snr_pink_db": 3.0,
        "impulse_prob": 0.015,
        "impulse_scale": 5.0,
    },
    "S4": {
        "name": "Ekstrem Stres Testi",
        "snr_pink_db": 0.0,
        "impulse_prob": 0.025,
        "impulse_scale": 6.0,
    },
}


# --- Gürültü formülleri ------------------------------------------------------


def mean_power(x: np.ndarray) -> float:
    """Sinyalin ortalama gücü (karelerinin ortalaması)."""
    return float(np.mean(x.astype(np.float64) ** 2))


def generate_pink_noise(
    signal: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Gücü frekansla 1/f oranında azalan gürültü üretir, miktarını SNR'ye göre ayarlar."""
    n = len(signal)
    spectrum = np.fft.rfft(rng.standard_normal(n))  # beyaz gürültünün frekansları
    freqs = np.fft.rfftfreq(n)
    gain = np.zeros_like(freqs)  # 0 Hz bileşeni sıfır kalır
    gain[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * gain, n=n)

    target_power = mean_power(signal) / 10.0 ** (snr_db / 10.0)
    pink *= np.sqrt(target_power / (mean_power(pink) + 1e-12))
    return pink.astype(np.float32)


def generate_impulse_noise(
    signal: np.ndarray, prob: float, scale: float, rng: np.random.Generator
) -> np.ndarray:
    """Rastgele örneklere ani darbeler koyar (Bernoulli-Gauss modeli)."""
    n = len(signal)
    hits = rng.random(n) < prob  # hangi örneklerde darbe var
    sigma = scale * float(np.std(signal.astype(np.float64)))
    amplitudes = rng.normal(0.0, sigma, size=n)  # darbelerin büyüklüğü
    return (hits * amplitudes).astype(np.float32)


# --- Ölçümler ----------------------------------------------------------------


def compute_kurtosis(x: np.ndarray) -> float:
    """Basıklık (kurtosis): sinyalde ani sivrilikler arttıkça büyür."""
    values = x.astype(np.float64)
    centered = values - values.mean()
    variance = np.mean(centered**2) + 1e-12
    return float(np.mean(centered**4) / variance**2)


def compute_metrics(clean: np.ndarray, noisy: np.ndarray, noise: np.ndarray) -> dict:
    """Gürültünün sinyali ne kadar değiştirdiğini özetler."""
    snr_db = 10.0 * np.log10(mean_power(clean) / (mean_power(noise) + 1e-12))
    return {
        "effective_snr_db": round(float(snr_db), 2),
        "clean_kurtosis": round(compute_kurtosis(clean), 3),
        "noisy_kurtosis": round(compute_kurtosis(noisy), 3),
        "clean_rms": round(float(np.sqrt(mean_power(clean))), 4),
        "noisy_rms": round(float(np.sqrt(mean_power(noisy))), 4),
    }


# --- Gürültü ekleme ----------------------------------------------------------


def apply_noise(
    signal: np.ndarray, mode: str, scenario_key: str, seed: int = 42
) -> tuple[np.ndarray, dict]:
    """Temiz sinyale gürültü ekler; (gürültülü sinyal, ölçümler) döndürür."""
    if mode not in VALID_MODES:
        raise ValueError(f"Geçersiz gürültü modu: {mode}. Seçenekler: {VALID_MODES}")
    if scenario_key not in SCENARIOS:
        raise ValueError(
            f"Geçersiz senaryo: {scenario_key}. Seçenekler: {list(SCENARIOS)}"
        )

    scenario = SCENARIOS[scenario_key]
    rng = np.random.default_rng(seed)
    clean = signal.astype(np.float32)
    noise = np.zeros_like(clean)
    if "pink" in mode:
        noise += generate_pink_noise(clean, scenario["snr_pink_db"], rng)
    if "impulse" in mode:
        noise += generate_impulse_noise(
            clean, scenario["impulse_prob"], scenario["impulse_scale"], rng
        )
    noisy = clean + noise
    return noisy, compute_metrics(clean, noisy, noise)


# --- Dosya işlemleri ---------------------------------------------------------


def process_mat_file(
    src_mat: Path, dst_mat: Path, mode: str, scenario_key: str, seed: int = 42
) -> dict:
    """Bir .mat dosyasının DE_time kaydına gürültü ekleyip yeni dosyaya yazar.

    Dosyadaki diğer kayıtlar (FE_time, BA_time, RPM) aynen kopyalanır.
    """
    mat = sio.loadmat(src_mat)
    de_keys = [k for k in mat if k.endswith("DE_time")]
    if not de_keys:
        raise ValueError(f"{src_mat}: 'DE_time' kanalı bulunamadı.")
    de_key = de_keys[0]

    noisy, metrics = apply_noise(mat[de_key].ravel(), mode, scenario_key, seed)

    contents = {k: v for k, v in mat.items() if not k.startswith("__")}
    contents[de_key] = noisy.reshape(mat[de_key].shape).astype(np.float64)
    dst_mat.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(dst_mat, contents, do_compression=True)
    return metrics


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    modes: Sequence[str],
    scenarios: Sequence[str],
    base_seed: int = 42,
) -> int:
    """Her tür ve senaryo için gürültülü bir set üretir; yazılan dosya sayısını döndürür."""
    mat_files = sorted(input_dir.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"{input_dir} klasöründe .mat dosyası bulunamadı.")

    for mode in modes:
        for key in scenarios:
            target_dir = output_dir / mode.replace("+", "_") / key
            # Her dosyanın tohumu sabit: tekrar çalıştırınca aynı gürültü üretilir.
            for index, src in enumerate(mat_files):
                dst = target_dir / src.name
                process_mat_file(src, dst, mode, key, base_seed + index)
            print(
                f"[TAMAM] Mod: {mode:12s} | Senaryo: {key} "
                f"({SCENARIOS[key]['name']}) -> {len(mat_files)} dosya"
            )
    return len(modes) * len(scenarios) * len(mat_files)


# --- Komut satırı ------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CWRU veri setine gürültü ekler.")
    parser.add_argument(
        "--input", type=Path, default=Path("data/cwru"), help="Temiz .mat klasörü"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/cwru_noisy"), help="Çıktı klasörü"
    )
    parser.add_argument(
        "--mode",
        default="all",
        choices=[*VALID_MODES, "all"],
        help="Gürültü türü (all: üç tür ayrı ayrı)",
    )
    parser.add_argument(
        "--scenario",
        default="all",
        choices=[*SCENARIOS, "all"],
        help="Gürültü senaryosu (all: S1..S4)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args()


def main():
    args = parse_args()
    modes = VALID_MODES if args.mode == "all" else [args.mode]
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    total = generate_dataset(args.input, args.output, modes, scenarios, args.seed)
    print(
        f"\nToplam {total} adet gürültülü .mat dosyası '{args.output}' altına kaydedildi."
    )


if __name__ == "__main__":
    main()
