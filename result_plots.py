"""Görselleştirme işi: bir veri klasörünün model çıktılarını hesaplar ve grafiğini çizer."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from data_loader import load_signal, make_windows
from model_runner import get_model, predict_windows
from result_interpreter import FAULT_TYPES, HEALTHY_CLASS, interpret

SIZES = ("007", "014", "021")
# grafikteki dosya grupları: sağlam, iç halka, bilya, dış halka (her biri 4 yükte)
BLOCKS = [["Normal"], *[[f"{k}{s}" for s in SIZES] for k in ("IR", "B", "OR")]]
CATEGORIES = {"Normal": (HEALTHY_CLASS,), **FAULT_TYPES}
# grafik İngilizce; komut satırı çıktısı Türkçe kaldığı için adlar burada çevrilir
LABELS = {
    "Normal": "Healthy",
    "İç halka": "Inner race",
    "Bilya": "Ball",
    "Dış halka": "Outer race",
}
# birbirinden kolay ayrılsın diye zıt renkler: yeşil, kırmızı, mavi, sarı
COLORS = {
    "Normal": "#007a1f",
    "İç halka": "#e3000f",
    "Bilya": "#2f6bff",
    "Dış halka": "#ffd000",
}
assert LABELS.keys() == COLORS.keys() == CATEGORIES.keys()
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FOOTNOTE = "* The record read from Normal_2 is a copy of the Normal_1 record (see README)."


def collect_results(data_dir: str) -> list[dict]:
    """Klasördeki 40 dosyayı modele verir; her dosyanın oranlarını ve sonucunu döndürür."""
    rows = []
    for block, prefixes in enumerate(BLOCKS):
        for name in (f"{prefix}_{load}" for prefix in prefixes for load in range(4)):
            windows = make_windows(load_signal(Path(data_dir) / f"{name}.mat"))
            preds = predict_windows(get_model(), windows)
            shares = {
                category: 100
                * int(torch.isin(preds, torch.tensor(ids)).sum())
                / len(preds)
                for category, ids in CATEGORIES.items()
            }
            row = {"name": name, "block": block, "shares": shares, **interpret(preds)}
            assert abs(sum(shares.values()) - 100) < 1e-6, name
            assert abs(100 - shares["Normal"] - row["percent"]) < 1e-6, name
            rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    """Sonuçları tablo olarak yazdırır."""
    print(f"{'Dosya':10s} {'Arızalı %':>9s}  {'Seviye':27s} En olası tür")
    for r in rows:
        fault = r["fault_name"] or "-"
        print(f"{r['name']:10s} {r['percent']:9.1f}  {r['level']:27s} {fault}")


def plot_results(rows: list[dict], title: str, png_path: str | None = None) -> None:
    """Dosya başına bir yığılmış çubuk çizer; png_path verilirse resmi kaydeder."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    # her satır 1 birim; dosya grupları arasında boşluk bırakılır
    y = [i + 0.8 * r["block"] for i, r in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(10, 11.5), facecolor="white")

    left = [0.0] * len(rows)
    for category, color in COLORS.items():
        widths = [r["shares"][category] for r in rows]
        drawn = [i for i, width in enumerate(widths) if width > 0]
        ax.barh(
            [y[i] for i in drawn],
            [widths[i] for i in drawn],
            left=[left[i] for i in drawn],
            height=0.74,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            label=LABELS[category] + ("" if category == "Normal" else " fault"),
        )
        left = [a + b for a, b in zip(left, widths, strict=True)]

    for position, r in zip(y, rows, strict=True):
        text = f"{r['percent']:.1f}".removesuffix(".0") + "% faulty"
        if r["fault_name"]:
            text += f" · {LABELS[r['fault_name']]}"
        ax.text(101.5, position, text, va="center", fontsize=8.5, color=MUTED)

    labels = [r["name"] + (" *" if r["name"] == "Normal_2" else "") for r in rows]
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_ylim(max(y) + 0.8, -0.8)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Share of windows in each file (%)", color=MUTED)
    ax.tick_params(axis="x", colors=MUTED)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(AXIS)

    ax.set_title(title, loc="left", pad=34, fontsize=13, color=INK)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=4,
        frameon=False,
        fontsize=9,
        labelcolor=MUTED,
    )
    fig.text(0.01, 0.005, FOOTNOTE, fontsize=8, color=MUTED)

    fig.tight_layout(rect=(0, 0.015, 1, 1))
    if png_path:
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.show()
