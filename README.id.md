# JalanAman

English: [README.md](README.md)

Sistem cerdas keselamatan jalan: empat model machine learning dari data kecelakaan dan foto rintangan, dikemas dalam satu aplikasi Streamlit.

## Tentang

JalanAman adalah proyek latihan yang dibuat oleh Mufid. Strukturnya mengikuti soal UAS take home mata kuliah Machine Learning (AIC01) di Universitas Bunda Mulia: pemilihan dataset, klasifikasi, clustering, aturan asosiasi, CNN, dan satu aplikasi demo. Semua analisis ada di satu notebook, [jalanaman.ipynb](jalanaman.ipynb). Proyek saudaranya adalah [JalanKu](https://github.com/MufidJK/jalanku).

## Yang bisa dilakukan

- **Klasifikasi:** memprediksi apakah sebuah kecelakaan termasuk Berat atau Ringan dari kondisi jalan dan waktu (SVM RBF vs MLP).
- **Clustering:** mengelompokkan kendaraan yang terlibat kecelakaan menurut usia pengemudi, usia kendaraan, dan kapasitas mesin (K-Means vs Agglomerative Ward).
- **Aturan asosiasi:** mencari kombinasi kondisi yang sering muncul bersama dalam kecelakaan (FP-Growth, dicek silang dengan Apriori).
- **CNN:** mengenali 6 jenis rintangan jalan dari foto (CNN vs SVM vs MLP).
- **Aplikasi Streamlit:** tiga tab yang memakai keempat model di atas: prediksi risiko dan segmen pengemudi, kombinasi faktor, dan pengenalan rintangan.

## Tangkapan layar

Tab "Prediksi risiko & segmen" setelah formulir diisi (desa, 60 mph, malam akhir pekan, motor 125 cc):

![Tab Prediksi risiko & segmen](docs/screenshots/tab1.png)

Tab "Kombinasi faktor" dengan pilihan Area: Desa dan Cahaya: Gelap tanpa lampu:

![Tab Kombinasi faktor](docs/screenshots/tab2.png)

Tab "Kenali rintangan" setelah mengunggah foto mobil:

![Tab Kenali rintangan](docs/screenshots/tab3.png)

## Hasil utama

Semua angka diambil dari output [jalanaman.ipynb](jalanaman.ipynb) (seed 5).

| Bagian | Hasil |
|---|---|
| Klasifikasi | SVM RBF terpilih: F1 kelas Berat 0,3875 dan recall Berat 0,5734 di 2.000 data test. |
| Kebocoran target | Dengan kolom yang bocor (misalnya keparahan hasil penyesuaian DfT), F1 Berat 0,9970. Tanpa kolom itu, F1 turun ke 0,3897. Skor 0,997 itu palsu. |
| Clustering | K = 4. Segmen "Pengemudi senior" punya porsi kecelakaan Berat tertinggi, 27,45%, dibanding rata-rata 25,23%. |
| Aturan asosiasi | 8.197 aturan (min_support 0,01, confidence ≥ 0,2). Aturan terkuat menuju Berat: `Batas: 60 mph + Hari: Akhir pekan → Keparahan: Berat`, lift 1,61 (1.435 kecelakaan). |
| CNN | Akurasi test 0,8696 (SVM 0,7948, MLP 0,6590). Saat gambar digeser 2 px, CNN hanya turun ke 0,8641, sedangkan SVM turun ke 0,7554 dan MLP ke 0,6141. |

## Data dan lisensi

- **STATS19 2024** (Collisions dan Vehicles), Department for Transport, Pemerintah Inggris: [Road Safety Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). Contains public sector information licensed under the Open Government Licence v3.0. Teks lisensinya ada di [nationalarchives.gov.uk](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Notebook mengunduh file ini otomatis ke `data/`.
- **ROD-Dataset** (Abtin Zandi dkk., [Kaggle](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset)), lisensi MIT. Sebagian gambarnya berasal dari Roboflow Universe dengan lisensi masing-masing (daftarnya di `citations.txt` dalam dataset).
- File crop `data/rod_crops_64.npz` tidak ada di repo. Notebook membangunnya ulang dari ROD (langkah unduhnya ada di Soal 5).

Lisensi MIT di [LICENSE](LICENSE) hanya berlaku untuk kode di repo ini. Dataset tetap memakai lisensinya sendiri.

## Cara menjalankan

Butuh Python 3.12. Semua perintah dijalankan di PowerShell (Windows) dari folder utama repo.

**Notebook** (memakai `requirements.txt` di folder utama):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab jalanaman.ipynb
```

**Aplikasi** (memakai `app/requirements.txt`, model sudah tersedia di `app/models/`):

```powershell
python -m venv venv-app
.\venv-app\Scripts\Activate.ps1
pip install -r app/requirements.txt
streamlit run app/app.py
```

Browser akan terbuka di `http://localhost:8501`. Jika PowerShell menolak `Activate.ps1`, jalankan dulu `Set-ExecutionPolicy -Scope Process Bypass`. Rincian aplikasi dan uji cepatnya ada di [app/README.md](app/README.md).

## Struktur folder

```
jalanaman.ipynb      notebook utama (Soal 1-8)
app/                 aplikasi Streamlit
  app.py             antarmuka
  inti.py            memuat model dan membuat prediksi
  models/            model tersimpan (SVM, K-Means, aturan, CNN)
  tests/             uji cepat tanpa browser
  requirements.txt   paket untuk aplikasi
docs/screenshots/    tangkapan layar aplikasi
data/                dataset (tidak ada di repo)
requirements.txt     paket untuk menjalankan ulang notebook
LICENSE              lisensi MIT untuk kode
```

## Keterbatasan

- Prediksi keparahan masih lemah. Precision Berat hanya 0,29, jadi sekitar 7 dari 10 peringatan Berat salah. Faktor yang paling menentukan, seperti kecepatan aktual atau sabuk pengaman, tidak ada di data. Model ini hanya cocok untuk penyaringan awal.
- Datanya dari Inggris tahun 2024 dan hanya mencakup kecelakaan dengan korban yang dilaporkan ke polisi. Hasilnya belum tentu berlaku di Indonesia.
- Selisih porsi Berat antar klaster kecil (23,45% sampai 27,45%), dan aturan asosiasi hanya menggambarkan kondisi di antara kecelakaan, bukan peluang terjadinya kecelakaan.
- CNN hanya mengenal 6 kelas tanpa kelas "lainnya", jadi truk atau bus akan dipaksa masuk ke salah satu kelas. Model juga masih overfit (akurasi train 0,9857, validasi 0,8667).

## Penggunaan AI

Sebagian besar kode dan draf teks di repo ini ditulis oleh Claude Code (Anthropic) dari prompt Mufid. Mufid yang menentukan tema dan dataset, memilih model akhir dan parameter penting (misalnya SVM, K = 4, min_support 0,01, CNN dengan dropout), dan meninjau setiap langkah sebelum lanjut. Rinciannya per bagian ada di Soal 8 dalam notebook.
