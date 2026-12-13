# csv_birlestirme.py
# Büyük CSV'den düşük güvenli satırları eler, iki CSV'yi birleştirir. Gerekli paket: pandas

import pandas as pd

DOSYA_1 = "katagorize2.csv"                    # 30.000 satırlık büyük dosya
DOSYA_2 = "yga_v2_ek_sentetik_yorumlar.csv"    # 5.500 satırlık dosya
CIKTI = "birlesik_yorumlar_filtreli.csv"       # eski birlesik_yorumlar2.csv'nin üstüne yazılmaz

GUVEN_ESIGI = 0.5   # bundan düşük guven_skoru olan satırlar elenir
GEREKLI_SUTUNLAR = ["yorum_metni", "kategori"]


def oku(dosya):
    # sep=None: ayırıcıyı (virgül ya da noktalı virgül) otomatik bulur
    veri = pd.read_csv(dosya, sep=None, engine="python", encoding="utf-8-sig", dtype="string")
    veri.columns = veri.columns.str.strip()
    return veri


def guven_filtresi(veri, dosya, esik):
    # guven_skoru esikten düşük olan satırları eler (sütun atılmadan ÖNCE çalışmalı)
    if "guven_skoru" not in veri.columns:
        raise SystemExit(f"{dosya} içinde guven_skoru sütunu yok. Mevcut sütunlar: {list(veri.columns)}")
    skor = pd.to_numeric(veri["guven_skoru"].str.replace(",", ".", regex=False), errors="coerce")
    tutulan = veri[skor >= esik].copy()
    print(f"{dosya}: guven_skoru < {esik} olan {len(veri) - len(tutulan):,} satır elendi, {len(tutulan):,} satır kaldı.")
    return tutulan


def sadece_gerekli_sutunlar(veri, dosya):
    # yorum_metni ve kategori kalır, puan, guven_skoru gibi diğer sütunlar atılır
    eksik = [s for s in GEREKLI_SUTUNLAR if s not in veri.columns]
    if eksik:
        raise SystemExit(f"{dosya} içinde eksik sütun: {eksik}. Mevcut sütunlar: {list(veri.columns)}")
    atilan = [s for s in veri.columns if s not in GEREKLI_SUTUNLAR]
    print(f"{dosya}: atılan sütunlar: {atilan if atilan else 'yok'}")
    return veri[GEREKLI_SUTUNLAR].copy()


a = guven_filtresi(oku(DOSYA_1), DOSYA_1, GUVEN_ESIGI)
a = sadece_gerekli_sutunlar(a, DOSYA_1)
b = sadece_gerekli_sutunlar(oku(DOSYA_2), DOSYA_2)
print(f"{DOSYA_1}: {len(a):,} satır")
print(f"{DOSYA_2}: {len(b):,} satır")

birlesik = pd.concat([a, b], ignore_index=True)
onceki = len(birlesik)
birlesik = birlesik.drop_duplicates()
print(f"{onceki:,} satır birleşti, {onceki - len(birlesik):,} birebir aynı satır silindi.")

print("\nKategori dağılımı:")
print(birlesik["kategori"].value_counts().to_string())

birlesik.to_csv(CIKTI, index=False, encoding="utf-8-sig")
print(f"\nKaydedildi: {CIKTI} ({len(birlesik):,} satır)")
