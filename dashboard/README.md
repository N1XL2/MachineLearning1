# Dashboard Sentimen Ulasan Layanan Publik

Halaman: Overview, Eksperimen, Prediksi Tunggal, Prediksi Batch.

## Menjalankan
```
python -m venv .venv
.venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m streamlit run app.py
```
Hapus baris tensorflow/torch/transformers di requirements.txt kalau LSTM dan IndoBERT tidak dipakai.

## Apa yang sudah jalan tanpa langkah tambahan
- Overview dan Eksperimen (data dari folder data/).
- Prediksi dengan 6 model Decision Tree (models/model_decision_tree.pkl).

## Menambah fitur
1. Confusion matrix untuk 12 model deep learning dan IndoBERT: jalankan SEL 1 di export_artifacts.py,
   taruh y_test.csv di folder data/.
2. Prediksi dengan LSTM dan IndoBERT: jalankan SEL 2 dan SEL 3 (model dilatih ulang lalu disimpan),
   taruh hasilnya di folder models/.
