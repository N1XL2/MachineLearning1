# =====================================================================
# SEL TAMBAHAN UNTUK NOTEBOOK COLAB (jalankan setelah notebook selesai)
# Tiap blok "# %%" adalah satu sel.
# Decision Tree TIDAK perlu diexport lagi: model_decision_tree.pkl sudah ada.
# =====================================================================


# %% SEL 1 (kecil, cepat): label data uji untuk confusion matrix di dashboard
import pandas as pd
pd.DataFrame({"y_test": y_test_bert.astype(str)}).to_csv("y_test.csv", index=False)
print(len(y_test_bert), "baris tersimpan di y_test.csv (taruh di folder data/ dashboard)")
from google.colab import files
files.download("y_test.csv")


# %% SEL 2 (opsional): LSTM-128 skenario EDA (LSTM terbaik)
# Model di notebook sudah dihapus (`del model`), jadi dilatih ulang lalu disimpan.
import json, os
import tensorflow as tf
os.makedirs("models", exist_ok=True)

tf.keras.backend.clear_session()
tf.random.set_seed(RANDOM_STATE)

cfg = next(c for c in konfigurasi_dl if c["nama"] == "LSTM-128")
tokenizer_dl, X_tr, X_va, X_te, max_len = hasil_eda          # skenario EDA
y_tr = y_train_eda_enc

model = buat_model(cfg["jenis"], cfg["units"], cfg["dropout"], cfg["learning_rate"])
model.fit(
    X_tr, y_tr,
    validation_data=(X_va, y_val_enc),
    epochs=EPOCHS, batch_size=cfg["batch_size"],
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ],
    verbose=1,
)

pred = model.predict(X_te, verbose=0).argmax(axis=1)
print("Accuracy data uji:", accuracy_score(y_test_enc, pred), "(di tabel hasil: 0.8431)")

model.save("models/lstm128_eda.keras")
with open("models/lstm128_eda_meta.json", "w", encoding="utf-8") as f:
    json.dump({
        "max_len": int(max_len),
        "classes": label_encoder.classes_.tolist(),
        "tokenizer": tokenizer_dl.to_json(),
    }, f)
print("Selesai: models/lstm128_eda.keras dan lstm128_eda_meta.json")


# %% SEL 3 (opsional, butuh GPU): IndoBERT LR 3e-5 skenario Baseline (model terbaik)
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW

assert torch.cuda.is_available(), "Aktifkan GPU: Runtime > Change runtime type > T4 GPU"

cfg = next(c for c in konfigurasi_bert if c["nama"] == "IndoBERT-LR-3e-5")
train_loader = DataLoader(
    SentimentDataset(X_train_bert, y_train_bert_enc, tokenizer_bert, MAX_LENGTH_BERT),
    batch_size=cfg["batch_size"], shuffle=True)
val_loader = DataLoader(
    SentimentDataset(X_val_bert, y_val_bert_enc, tokenizer_bert, MAX_LENGTH_BERT),
    batch_size=cfg["batch_size"])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=NUM_CLASSES_BERT,
    id2label=id2label_custom, label2id=label2id_custom).to(device)

optimizer = AdamW(model.parameters(), lr=cfg["learning_rate"])
total = len(train_loader) * cfg["epochs"]
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
scaler = torch.amp.GradScaler("cuda")

best_f1, best_state = -1, None
for epoch in range(cfg["epochs"]):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda"):
            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            ).loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
    acc, f1 = evaluasi_validation(model, val_loader)
    print(f"Epoch {epoch + 1}: val acc {acc:.4f} | val F1 {f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.save_pretrained("models/indobert")
tokenizer_bert.save_pretrained("models/indobert")
print("Selesai: models/indobert")


# %% SEL 4: unduh model hasil sel 2 dan 3 (IndoBERT besar, +- 440 MB)
# !zip -r artifacts.zip models
# from google.colab import files
# files.download("artifacts.zip")
