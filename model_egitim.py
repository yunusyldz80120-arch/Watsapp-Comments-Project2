# model_egitim.py
# CUDA destekli PyTorch ile birlikte transformers, accelerate, pandas ve scikit-learn gerekir.

import json
import unicodedata
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


KLASOR = Path(__file__).resolve().parent
CSV_DOSYASI = KLASOR / "birlesik_yorumlar_filtreli.csv"
CIKTI_KLASORU = KLASOR / "berturk_yga_modeli"

MODEL_ADI = "dbmdz/bert-base-turkish-cased"
METIN_SUTUNU = "yorum_metni"
ETIKET_SUTUNU = "kategori"

SEED = 42
MAX_TOKEN = 128
EPOCH = 3
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 2
LEARNING_RATE = 2e-5


class YorumDataset(Dataset):
    def __init__(self, veri, tokenizer, etiket_id):
        self.tokenlar = tokenizer(
            veri[METIN_SUTUNU].tolist(),
            truncation=True,
            max_length=MAX_TOKEN,
        )
        self.etiketler = veri[ETIKET_SUTUNU].map(etiket_id).tolist()

    def __len__(self):
        return len(self.etiketler)

    def __getitem__(self, indeks):
        ornek = {alan: degerler[indeks] for alan, degerler in self.tokenlar.items()}
        ornek["labels"] = self.etiketler[indeks]
        return ornek


def yorum_anahtari(metin):
    metin = unicodedata.normalize("NFKC", metin)
    metin = metin.translate(str.maketrans("Iİ", "ıi")).casefold()
    return " ".join(metin.split())


def veriyi_yukle():
    veri = pd.read_csv(CSV_DOSYASI, encoding="utf-8-sig", dtype="string")
    veri.columns = veri.columns.str.strip()

    gerekli = {METIN_SUTUNU, ETIKET_SUTUNU}
    eksik = gerekli.difference(veri.columns)
    if eksik:
        raise ValueError(f"CSV'de eksik sütunlar: {', '.join(sorted(eksik))}")

    veri = veri[[METIN_SUTUNU, ETIKET_SUTUNU]].dropna().copy()
    veri[METIN_SUTUNU] = veri[METIN_SUTUNU].str.strip()
    veri[ETIKET_SUTUNU] = veri[ETIKET_SUTUNU].str.strip()
    veri = veri[
        veri[METIN_SUTUNU].ne("") & veri[ETIKET_SUTUNU].ne("")
    ].copy()

    # Aynı yorumun eğitim ve test setlerine birlikte girmesini önle.
    veri["_anahtar"] = veri[METIN_SUTUNU].map(yorum_anahtari)
    etiket_sayisi = veri.groupby("_anahtar")[ETIKET_SUTUNU].transform("nunique")
    celiskili_satir = int(etiket_sayisi.gt(1).sum())
    veri = (
        veri.loc[etiket_sayisi.eq(1)]
        .drop_duplicates(subset="_anahtar")
        .drop(columns="_anahtar")
        .reset_index(drop=True)
    )

    print(f"Kullanılacak benzersiz yorum: {len(veri):,}")
    print(f"Etiket çelişkisi nedeniyle elenen satır: {celiskili_satir:,}")
    print(veri[ETIKET_SUTUNU].value_counts().to_string())

    if veri[ETIKET_SUTUNU].nunique() < 2:
        raise ValueError("Eğitim için en az iki kategori gerekli.")

    return veri


def metrikleri_hesapla(tahmin):
    tahmin_id = tahmin.predictions.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(tahmin.label_ids, tahmin_id),
        "f1_macro": f1_score(
            tahmin.label_ids,
            tahmin_id,
            average="macro",
            zero_division=0,
        ),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA bulunamadı. CUDA destekli PyTorch ve NVIDIA sürücüsünü kontrol et."
        )

    print(f"Kullanılan GPU: {torch.cuda.get_device_name(0)}")
    set_seed(SEED)
    veri = veriyi_yukle()

    etiketler = sorted(veri[ETIKET_SUTUNU].unique().tolist())
    etiket_id = {etiket: indeks for indeks, etiket in enumerate(etiketler)}
    id_etiket = {indeks: etiket for etiket, indeks in etiket_id.items()}

    # Kategori oranlarını koruyarak %80 eğitim, %10 doğrulama, %10 test ayır.
    egitim, kalan = train_test_split(
        veri,
        test_size=0.20,
        stratify=veri[ETIKET_SUTUNU],
        random_state=SEED,
    )
    dogrulama, test = train_test_split(
        kalan,
        test_size=0.50,
        stratify=kalan[ETIKET_SUTUNU],
        random_state=SEED,
    )
    print(f"Eğitim: {len(egitim):,} | Doğrulama: {len(dogrulama):,} | Test: {len(test):,}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ADI,
        num_labels=len(etiketler),
        label2id=etiket_id,
        id2label=id_etiket,
    )

    ayarlar = TrainingArguments(
        output_dir=str(CIKTI_KLASORU / "checkpointler"),
        num_train_epochs=EPOCH,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        fp16=True,
        gradient_checkpointing=True,
        weight_decay=0.01,
        warmup_steps=83,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=ayarlar,
        train_dataset=YorumDataset(egitim, tokenizer, etiket_id),
        eval_dataset=YorumDataset(dogrulama, tokenizer, etiket_id),
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=metrikleri_hesapla,
        processing_class=tokenizer,
    )

    trainer.train()

    en_iyi_model = CIKTI_KLASORU / "en_iyi_model"
    trainer.save_model(str(en_iyi_model))
    tokenizer.save_pretrained(str(en_iyi_model))

    sonuc = trainer.predict(YorumDataset(test, tokenizer, etiket_id))
    rapor = classification_report(
        sonuc.label_ids,
        sonuc.predictions.argmax(axis=-1),
        labels=list(range(len(etiketler))),
        target_names=etiketler,
        digits=4,
        zero_division=0,
    )

    print("\nTest sonuçları\n")
    print(rapor)
    (CIKTI_KLASORU / "test_raporu.txt").write_text(rapor, encoding="utf-8")
    (CIKTI_KLASORU / "test_metrikleri.json").write_text(
        json.dumps(sonuc.metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Model kaydedildi: {en_iyi_model}")


if __name__ == "__main__":
    main()