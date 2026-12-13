"""Preprocessing, pemuatan model, dan prediksi.

Preprocessing di sini harus sama persis dengan yang dipakai saat training
di notebook, kalau tidak hasil prediksi akan bergeser.
"""
import json
import re
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
LABELS = ["negatif", "netral", "positif", "others"]

# ---------------------------------------------------------------- preprocessing
KATA_DIPERTAHANKAN = {
    "tidak", "bukan", "belum", "jangan", "tanpa", "kurang", "gagal", "susah",
    "bisa", "baik", "sangat", "lebih", "banget",
}

NORMALISASI = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "tdk": "tidak", "gk": "tidak", "ngk": "tidak",
    "gabisa": "tidak bisa", "jgn": "jangan",
    "bgt": "banget", "bgtt": "banget",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "karna": "karena", "knp": "kenapa", "gmn": "bagaimana", "gmna": "bagaimana",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum",
    "belom": "belum", "bkn": "bukan", "tp": "tapi", "dr": "dari",
    "sy": "saya", "mlh": "malah", "ttp": "tetap", "bbrpa": "beberapa",
    "pdahal": "padahal", "mhon": "mohon", "psswrd": "password",
    "apk": "aplikasi", "apknya": "aplikasinya", "app": "aplikasi",
    "mantul": "mantap", "mantab": "mantap", "lemot": "lambat",
}

_stop = None


def _stopwords():
    """Pakai data/stopwords_id.txt (hasil export dari notebook) kalau ada."""
    global _stop
    if _stop is not None:
        return _stop
    f = BASE / "data" / "stopwords_id.txt"
    if f.exists():
        _stop = set(f.read_text(encoding="utf-8").split())
    else:
        import nltk
        from nltk.corpus import stopwords
        try:
            words = stopwords.words("indonesian")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("indonesian")
        _stop = set(words) - KATA_DIPERTAHANKAN
    return _stop


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def prep_full(text):
    """Untuk Decision Tree dan LSTM (kolom text_preprocessed di notebook)."""
    t = clean_text(text)
    t = " ".join(NORMALISASI.get(w, w) for w in t.split())
    stop = _stopwords()
    return " ".join(w for w in t.split() if w not in stop)


def prep_light(text):
    """Untuk IndoBERT (clean_text_fast di notebook)."""
    text = re.sub(r"[^a-z\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- registry model
ML_PKL = MODEL_DIR / "model_decision_tree.pkl"
ML_KUNCI = [
    "EDA - N-gram (1,2)", "Baseline - N-gram (1,2)", "Baseline - BoW",
    "EDA - BoW", "EDA - TF-IDF", "Baseline - TF-IDF",
]

SPEC = {
    "IndoBERT (LR 3e-5, Baseline)": {
        "kind": "bert", "path": MODEL_DIR / "indobert", "prep": prep_light,
        "ket": "Fine-tuning indobert-base-p1, 3 epoch",
    },
    "LSTM-128 (EDA)": {
        "kind": "keras", "path": MODEL_DIR / "lstm128_eda.keras", "prep": prep_full,
        "meta": MODEL_DIR / "lstm128_eda_meta.json",
        "ket": "Embedding 128, LSTM 128 unit, data latih + augmentasi EDA",
    },
}
for _k in ML_KUNCI:
    SPEC[f"Decision Tree · {_k.replace(' - ', ' · ')}"] = {
        "kind": "sklearn", "path": ML_PKL, "key": _k, "prep": prep_full,
        "ket": f"Decision Tree dengan fitur {_k.split(' - ')[1]}, skenario {_k.split(' - ')[0]}",
    }

_ML_CACHE = {}


def tersedia():
    return [n for n, s in SPEC.items() if s["path"].exists()]


def load(name):
    s = SPEC[name]
    if s["kind"] == "sklearn":
        import joblib
        if "d" not in _ML_CACHE:
            _ML_CACHE["d"] = joblib.load(s["path"])
        m = _ML_CACHE["d"][s["key"]]
        return {"model": m, "classes": list(m.classes_)}

    if s["kind"] == "keras":
        from tensorflow import keras
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
        meta = json.loads(s["meta"].read_text(encoding="utf-8"))
        return {
            "model": keras.models.load_model(s["path"]),
            "tok": tokenizer_from_json(meta["tokenizer"]),
            "max_len": meta["max_len"],
            "classes": meta["classes"],
        }

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(s["path"])
    model = AutoModelForSequenceClassification.from_pretrained(s["path"]).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    classes = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return {"model": model, "tok": tok, "classes": classes, "device": device}


def _urut(probs, classes):
    """Susun kolom probabilitas ke urutan LABELS."""
    idx = [classes.index(l) for l in LABELS]
    return np.asarray(probs)[:, idx]


def predict_proba(name, bundle, teks, progress=None):
    """Return (probabilitas [n, 4] urutan LABELS, teks hasil preprocessing)."""
    s = SPEC[name]
    bersih = [s["prep"](t) for t in teks]

    if s["kind"] == "sklearn":
        probs = bundle["model"].predict_proba(bersih)

    elif s["kind"] == "keras":
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        seq = bundle["tok"].texts_to_sequences(bersih)
        seq = [x if x else [1] for x in seq]  # teks kosong -> token OOV
        x = pad_sequences(seq, maxlen=bundle["max_len"], padding="post", truncating="post")
        probs = bundle["model"].predict(x, batch_size=256, verbose=0)

    else:
        import torch
        tok, model, dev = bundle["tok"], bundle["model"], bundle["device"]
        out, bs = [], 32
        for i in range(0, len(bersih), bs):
            enc = tok(bersih[i:i + bs], padding=True, truncation=True,
                      max_length=128, return_tensors="pt").to(dev)
            with torch.no_grad():
                logits = model(**enc).logits
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
            if progress:
                progress(min(i + bs, len(bersih)) / len(bersih))
        probs = np.vstack(out)

    return _urut(probs, bundle["classes"]), bersih
