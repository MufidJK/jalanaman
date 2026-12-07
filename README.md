# JalanAman

Sistem cerdas tahap awal bertema keselamatan jalan, dibuat untuk UAS AIC01 Machine Learning (take home) di Universitas Bunda Mulia.
Kelompok 5 (seed / random_state = 5). Anggota: Mufid, Nicksen, Kenzu.

Empat kemampuan:
1. Klasifikasi: memprediksi keparahan kecelakaan (SVM dan MLP), data STATS19 Inggris.
2. Clustering: segmentasi kendaraan/pengemudi (K-Means dan Hierarchical Ward).
3. Association mining: kombinasi kondisi kecelakaan (Apriori / FP-Growth).
4. CNN: mengenali jenis rintangan dari gambar (ROD-Dataset).

Semuanya dikemas dalam satu aplikasi Streamlit.

## Struktur folder

```
AIC01_UAS_Template_Jawaban.ipynb   notebook jawaban final
notebooks/                          notebook kerja tiap anggota
data/                               dataset (tidak di-commit, lihat kode unduh di notebook)
app/                                aplikasi Streamlit (app.py), model tersimpan (models/), app/requirements.txt
requirements.txt                    paket untuk menjalankan ulang notebook
```

## Dua file requirements

- `requirements.txt` (folder utama): semua paket untuk **menjalankan ulang notebook** Soal 2–5 (`pip install -r requirements.txt`).
- `app/requirements.txt`: paket untuk **menjalankan aplikasi** saja (Streamlit, scikit-learn, TensorFlow, dll., dengan versi yang sama).

Cara menjalankan aplikasi ada di [app/README.md](app/README.md). Singkatnya, dari folder utama:

```powershell
pip install -r app/requirements.txt
streamlit run app/app.py
```
