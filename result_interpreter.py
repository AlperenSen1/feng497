"""Yorum işi: modelin pencere tahminlerini oran, seviye ve arıza türüne çevirir."""
import torch

HEALTHY_CLASS = 0   # model çıktısında sınıf 0 = Normal (sağlıklı)

# Sağlıksız pencere oranına (%) göre seviye bantları: (üst sınır, seviye adı)
LEVELS = [
    (10, "Normal"),
    (30, "İzlenmeli (hafif belirti)"),
    (60, "Olası arıza"),
    (90, "Güçlü arıza belirtisi"),
    (float("inf"), "Çok güçlü arıza belirtisi"),
]

# Arıza türü -> model sınıf numaraları (küçük/orta/büyük hasar boyutları birleştirildi)
FAULT_TYPES = {
    "İç halka": (1, 4, 7),
    "Bilya": (2, 5, 8),
    "Dış halka": (3, 6, 9),
}
TYPE_MIN_PERCENT = 30   # arıza türü, "Olası arıza" seviyesinden itibaren gösterilir


def get_level(percent):
    """Sağlıksız pencere oranına (%) karşılık gelen seviye adını döndürür."""
    for upper, name in LEVELS:
        if percent < upper:
            return name


def dominant_fault_type(preds):
    """Sağlıksız pencereler arasında en çok seçilen arıza türünü ve payını (%) döndürür."""
    unhealthy = preds[preds != HEALTHY_CLASS]
    counts = {
        name: int(torch.isin(unhealthy, torch.tensor(ids)).sum())
        for name, ids in FAULT_TYPES.items()
    }
    name = max(counts, key=lambda n: counts[n])
    return name, 100 * counts[name] / len(unhealthy)


def interpret(preds):
    """Pencere tahminlerinden sonucu çıkarır.

    Oran TYPE_MIN_PERCENT altındaysa fault_name ve fault_share None olur.
    """
    percent = 100 * int((preds != HEALTHY_CLASS).sum()) / len(preds)
    fault_name = fault_share = None
    if percent >= TYPE_MIN_PERCENT:
        fault_name, fault_share = dominant_fault_type(preds)
    return {
        "percent": percent,
        "level": get_level(percent),
        "fault_name": fault_name,
        "fault_share": fault_share,
    }
