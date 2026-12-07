"""Programın başladığı yer: bir CWRU .mat dosyasını analiz eder ve sonucu yazdırır.

Kullanım:
    .venv\\Scripts\\python.exe main.py
    (program "Dosya yolu:" diye sorar, yolu ayrı satıra yazın)

    ya da tek satırda:
    .venv\\Scripts\\python.exe main.py data\\cwru\\IR007_0.mat
"""
import argparse
from pathlib import Path

from data_loader import load_signal, make_windows
from model_runner import get_model, predict_windows
from result_interpreter import interpret


def analyze_file(path):
    """Veriyi okur, modele sorar, cevabı yorumlar; sonucu sözlük olarak döndürür."""
    windows = make_windows(load_signal(path))
    return interpret(predict_windows(get_model(), windows))


def main():
    ap = argparse.ArgumentParser(
        description="Bir CWRU .mat dosyasını analiz eder ve sonucu yazdırır."
    )
    ap.add_argument(
        "mat_file",
        type=Path,
        nargs="?",
        help="CWRU .mat dosyasının yolu (verilmezse program sorar)",
    )
    args = ap.parse_args()

    if args.mat_file is None:
        raw = input("Dosya yolu: ").strip().strip('"')
        if not raw:
            raise SystemExit("Dosya yolu girilmedi.")
        args.mat_file = Path(raw)

    if not args.mat_file.is_file():
        raise SystemExit(f"Dosya bulunamadı: {args.mat_file}")

    result = analyze_file(args.mat_file)

    print(f"Dosya                   : {args.mat_file.name}")
    print(f"Sağlıksız pencere oranı : %{result['percent']:.1f}")
    print(f"Seviye                  : {result['level']}")
    if result["fault_name"] is not None:
        print(
            f"En olası arıza türü     : {result['fault_name']} "
            f"[sağlıksız pencerelerdeki payı: %{result['fault_share']:.1f}]"
        )


if __name__ == "__main__":
    main()
