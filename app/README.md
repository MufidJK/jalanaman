# Aplikasi JalanAman (Soal 6)

Aplikasi Streamlit yang menggabungkan hasil Soal 2-5 di [jalanaman.ipynb](../jalanaman.ipynb): prediksi risiko
kecelakaan berat, segmen pengemudi, kombinasi faktor kecelakaan, dan pengenalan rintangan dari foto. Dibuat oleh Mufid.

Data: kecelakaan lalu lintas Inggris STATS19 2024 dan ROD-Dataset. Ini prototipe akademik, bukan alat resmi.

## Cara menjalankan (Windows)

Butuh Python 3.12. Jalankan perintah berikut di PowerShell, **dari folder utama repo** (folder yang berisi `app/`):

```powershell
python -m venv venv-app
.\venv-app\Scripts\Activate.ps1
pip install -r app/requirements.txt
streamlit run app/app.py
```

Browser akan terbuka di `http://localhost:8501`. Hentikan aplikasi dengan `Ctrl+C` di terminal.

- Jika PowerShell menolak `Activate.ps1`, jalankan dulu `Set-ExecutionPolicy -Scope Process Bypass`.
- Model dibaca dari `app/models/` dengan path relatif terhadap `app.py`, jadi tidak perlu mengatur path.
  Kalau sebuah file model hilang atau gagal dimuat, aplikasi menampilkan pesan kesalahan berbahasa
  Indonesia, dan tab lainnya tetap bisa dipakai.
- `app/requirements.txt` hanya berisi paket aplikasi. Untuk menjalankan ulang notebook, pakai
  `requirements.txt` di folder utama.

## Isi tiap tab

| Tab | Isi | Model |
|---|---|---|
| **Prediksi risiko & segmen** | Satu formulir dengan dua bagian. *Kondisi jalan & waktu* (9 isian) menghasilkan "Risiko kecelakaan berat: TINGGI / RENDAH" beserta skor model di meteran. *Pengemudi & kendaraan* (usia pengemudi, usia kendaraan, kapasitas mesin) menghasilkan nama segmen, aksi yang disarankan, dan % kecelakaan berat di segmen itu dibanding rata-rata 25,23%. Isian kosong atau di luar batas akan ditolak dengan pesan yang jelas. | SVM RBF (`klasifikasi.pkl`), K-Means K = 4 (`klaster.pkl`) |
| **Kombinasi faktor** | Pilih kondisi per kelompok (cuaca, cahaya, batas kecepatan, area, dll.). Aplikasi menampilkan aturan asosiasi yang semua syaratnya ada di pilihan Anda, diurutkan menurut lift, lengkap dengan support, confidence, lift, dan jumlah kecelakaan. Aturan yang berujung "Keparahan: Berat" diberi warna kuning. Aturan struktural dan aturan dengan lift ≈ 1 disembunyikan, tetapi bisa ditampilkan dengan sakelar. Bagian bawah memuat kotak "Rekomendasi paket penanganan". | FP-Growth (`aturan.csv`) |
| **Kenali rintangan** | Unggah foto JPG/PNG yang berisi satu objek. Aplikasi menampilkan 3 tebakan teratas beserta peluangnya. Jika tebakan teratas di bawah 50%, muncul pesan "Model tidak yakin". Model hanya mengenal 6 kelas, dan file yang rusak akan ditolak. | CNN (`cnn.keras`) |

## Uji cepat

```powershell
python app/tests/uji_model.py      # memuat semua model dan menjalankan prediksi contoh per tab
python app/tests/uji_app.py        # menjalankan alur antarmuka (formulir, validasi, aturan, unggah) tanpa browser
```
