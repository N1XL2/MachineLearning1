import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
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
# Model dicari otomatis di folder models/ (termasuk semua subfolder), berdasarkan nama file
# hasil ekspor notebook, misalnya "EDA_-_LSTM-128.keras" atau "Baseline_-_BoW.pkl".
ML_KUNCI = [
    "EDA - N-gram (1,2)", "Baseline - N-gram (1,2)", "Baseline - BoW",
    "EDA - BoW", "EDA - TF-IDF", "Baseline - TF-IDF",
]
DL_KUNCI = [
    "EDA - LSTM-128", "Baseline - LSTM-64", "EDA - LSTM-64", "Baseline - LSTM-128",
    "Baseline - RNN-128", "EDA - RNN-128", "EDA - RNN-64", "Baseline - RNN-64",
]


def _san(nama):
    """Nama eksperimen -> nama file, mengikuti cara notebook menyimpan."""
    return re.sub(r"[^\w\-]+", "_", nama)


def _cari(nama):
    """Cari file atau folder bernama `nama` di dalam models/ (rekursif)."""
    if not MODEL_DIR.exists():
        return None
    hasil = sorted(MODEL_DIR.rglob(nama))
    return hasil[0] if hasil else None


SPEC = {
    "IndoBERT (LoRA)": {
        "kind": "bert", "prep": prep_light,
        "ket": "IndoBERT (indobert-base-p1) dengan adapter LoRA hasil fine-tuning",
    },
}
for _k in DL_KUNCI:
    _sk, _m = _k.split(" - ")
    SPEC[f"{_m} · {_sk}"] = {
        "kind": "keras", "key": _k, "skenario": _sk, "prep": prep_full,
        "ket": f"{_m}, skenario {_sk}",
    }
for _k in ML_KUNCI:
    SPEC[f"Decision Tree · {_k.replace(' - ', ' · ')}"] = {
        "kind": "sklearn", "key": _k, "prep": prep_full,
        "ket": f"Decision Tree dengan fitur {_k.split(' - ')[1]}, skenario {_k.split(' - ')[0]}",
    }


def _ada(s):
    if s["kind"] == "sklearn":
        return _cari(_san(s["key"]) + ".pkl") is not None or _cari("model_decision_tree.pkl") is not None
    if s["kind"] == "keras":
        return all(_cari(f) is not None for f in (
            _san(s["key"]) + ".keras", f"tokenizer_{s['skenario']}.pkl", "label_encoder.pkl"))
    return _cari("adapter_config.json") is not None and _cari("label_encoder_bert.pkl") is not None


def tersedia():
    return [n for n, s in SPEC.items() if _ada(s)]


_ML_CACHE = {}


def load(name):
    import joblib
    s = SPEC[name]

    if s["kind"] == "sklearn":
        f = _cari(_san(s["key"]) + ".pkl")
        if f is not None:
            m = joblib.load(f)
            if isinstance(m, dict):
                m = m.get(s["key"], next(iter(m.values())))
        else:  # cadangan: satu file berisi dict semua model
            if "d" not in _ML_CACHE:
                _ML_CACHE["d"] = joblib.load(_cari("model_decision_tree.pkl"))
            m = _ML_CACHE["d"][s["key"]]
        return {"model": m, "classes": list(m.classes_)}

    if s["kind"] == "keras":
        from tensorflow import keras
        model = keras.models.load_model(_cari(_san(s["key"]) + ".keras"))
        tok = joblib.load(_cari(f"tokenizer_{s['skenario']}.pkl"))
        classes = [str(c) for c in joblib.load(_cari("label_encoder.pkl")).classes_]
        max_len = model.input_shape[1]
        if not max_len:
            cfg = _cari("config_dl.json")
            max_len = json.loads(cfg.read_text(encoding="utf-8")).get("max_len") if cfg else None
        if not max_len:
            raise RuntimeError("Panjang urutan (max_len) model tidak ditemukan.")
        return {"model": model, "tok": tok, "max_len": int(max_len), "classes": classes}

    # IndoBERT + adapter LoRA: base model diunduh dari Hugging Face saat pertama dipakai
    import torch
    from peft import AutoPeftModelForSequenceClassification
    from transformers import AutoTokenizer
    adir = _cari("adapter_config.json").parent
    classes = [str(c) for c in joblib.load(_cari("label_encoder_bert.pkl")).classes_]
    model = AutoPeftModelForSequenceClassification.from_pretrained(adir, num_labels=len(classes))
    try:
        model = model.merge_and_unload()   # lebih cepat saat prediksi
    except Exception:
        pass
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return {"model": model, "tok": AutoTokenizer.from_pretrained(adir),
            "classes": classes, "device": device}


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
        try:
            from keras.utils import pad_sequences
        except Exception:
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