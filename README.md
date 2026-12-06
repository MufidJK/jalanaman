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
app/                                aplikasi Streamlit, model tersimpan, requirements.txt
```

Cara menjalankan aplikasi akan ditulis di `app/README.md`.
