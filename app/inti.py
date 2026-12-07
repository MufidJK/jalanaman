"""Logika JalanAman tanpa Streamlit: memuat model dan membuat prediksi.

Dipakai oleh app.py dan oleh tests/uji_model.py (Kelompok 5, Mufid).
Semua path relatif terhadap folder file ini, jadi aplikasi bisa dijalankan dari folder mana pun.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

FOLDER_MODEL = Path(__file__).resolve().parent / "models"

# % Berat seluruh kendaraan di data clustering (Soal 3), dipakai sebagai pembanding segmen.
PERSEN_BERAT_KESELURUHAN = 25.23

# Angka uji model klasifikasi SVM di 2.000 data test (Soal 2c).
UJI_SVM = {"recall": 0.57, "precision": 0.29}

# Kategori item aturan asosiasi (awalan sebelum ":") -> judul yang ditampilkan, urutan tampil.
KATEGORI_ATURAN = {
    "Cuaca": "Cuaca",
    "Cahaya": "Cahaya",
    "Permukaan": "Permukaan jalan",
    "Batas": "Batas kecepatan",
    "Area": "Area",
    "Jalan": "Jenis jalan",
    "Simpang": "Persimpangan",
    "Waktu": "Waktu",
    "Hari": "Hari",
    "Kendaraan": "Jumlah kendaraan",
}
ITEM_BERAT = "Keparahan: Berat"


# ---------------------------------------------------------------- pemuatan model
def muat_json(nama: str) -> dict:
    with open(FOLDER_MODEL / nama, encoding="utf-8") as f:
        return json.load(f)


def muat_klasifikasi():
    """Pipeline SVM (Soal 2) + metadata fitur."""
    meta = muat_json("klasifikasi_fitur.json")
    model = joblib.load(FOLDER_MODEL / meta["file_model"])
    return model, meta


def muat_klaster() -> dict:
    """Paket clustering (Soal 3): praproses, kmeans, nama/aksi klaster, % Berat, batas input."""
    paket = joblib.load(FOLDER_MODEL / "klaster.pkl")
    wajib = {"praproses", "kmeans", "nama_klaster", "persen_berat", "batas_input", "fitur_input"}
    kurang = wajib - set(paket)
    if kurang:
        raise KeyError(f"klaster.pkl tidak lengkap, kunci hilang: {sorted(kurang)}")
    return paket


def muat_aturan() -> pd.DataFrame:
    """Aturan asosiasi (Soal 4). Kolom antecedents/consequents diubah ke frozenset."""
    df = pd.read_csv(FOLDER_MODEL / "aturan.csv")
    for kol in ("antecedents", "consequents"):
        df[kol + "_set"] = df[kol].map(lambda s: frozenset(x.strip() for x in s.split(", ")))
    return df


def muat_cnn():
    """Model CNN (Soal 5) + metadata kelas. TensorFlow diimpor di sini saja (lambat)."""
    import tensorflow as tf  # noqa: PLC0415

    meta = muat_json("cnn_kelas.json")
    model = tf.keras.models.load_model(FOLDER_MODEL / meta["file_model"], compile=False)
    return model, meta


# ---------------------------------------------------------------- Soal 2: klasifikasi
def prediksi_risiko(model, meta: dict, nilai: dict) -> dict:
    """nilai: {nama_fitur: kode}. Skor > 0 berarti model menebak Berat."""
    df = pd.DataFrame([nilai])[meta["urutan_kolom"]]
    skor = float(model.decision_function(df)[0])
    return {"skor": skor, "berat": skor > 0}


# ---------------------------------------------------------------- Soal 3: clustering
def cek_batas(paket: dict, nilai: dict) -> list[str]:
    """Pesan kesalahan untuk nilai kosong / di luar batas (kosong = semua valid)."""
    label = {"age_of_driver": "Usia pengemudi", "age_of_vehicle": "Usia kendaraan",
             "engine_capacity_cc": "Kapasitas mesin"}
    pesan = []
    for kol, (lo, hi) in paket["batas_input"].items():
        v = nilai.get(kol)
        if v is None:
            pesan.append(f"{label[kol]} belum diisi.")
        elif not lo <= v <= hi:
            pesan.append(f"{label[kol]} harus antara {lo} dan {hi} (Anda mengisi {v}).")
    return pesan


def prediksi_segmen(paket: dict, nilai: dict) -> dict:
    df = pd.DataFrame([nilai])[paket["fitur_input"]]
    k = int(paket["kmeans"].predict(paket["praproses"].transform(df))[0])
    info = paket["nama_klaster"][k]
    persen = float(paket["persen_berat"][k])
    return {"klaster": k, "nama": info["nama"], "aksi": info["aksi"], "persen_berat": persen,
            "selisih": persen - PERSEN_BERAT_KESELURUHAN}


# ---------------------------------------------------------------- Soal 4: aturan asosiasi
def item_kondisi(aturan: pd.DataFrame) -> dict[str, list[str]]:
    """Item yang bisa dipilih pengguna, dikelompokkan per kategori (tanpa item Keparahan)."""
    semua = set().union(*aturan["antecedents_set"], *aturan["consequents_set"])
    grup = {k: [] for k in KATEGORI_ATURAN}
    for it in sorted(semua):
        awalan = it.split(":")[0]
        if awalan in grup:
            grup[awalan].append(it)
    return grup


def cari_aturan(aturan: pd.DataFrame, dipilih: set[str], tampilkan_tidak_informatif=False) -> pd.DataFrame:
    """Aturan yang semua antecedent-nya ada di pilihan, dan consequent-nya belum dipilih."""
    dipilih = frozenset(dipilih)
    cocok = aturan["antecedents_set"].map(lambda a: a <= dipilih) & \
        aturan["consequents_set"].map(lambda c: not (c & dipilih))
    hasil = aturan[cocok]
    if not tampilkan_tidak_informatif:
        hasil = hasil[~(hasil["struktural"] | hasil["lift_mendekati_1"])]
    hasil = hasil.sort_values(["lift", "confidence"], ascending=False).copy()
    hasil["ke_berat"] = hasil["consequents"].eq(ITEM_BERAT)
    hasil["catatan"] = np.select(
        [hasil["struktural"], hasil["lift_mendekati_1"]],
        ["tidak informatif (struktural)", "tidak informatif (lift ≈ 1)"], "")
    return hasil.reset_index(drop=True)


# ---------------------------------------------------------------- Soal 5: CNN
def praproses_gambar(data: bytes, ukuran: int = 64) -> tuple[Image.Image, np.ndarray]:
    """Bytes gambar -> (gambar asli RGB, array 64x64x3 skala 0-1).

    Sama seperti di notebook: crop persegi (di sini di tengah gambar, karena tidak ada kotak
    label), resize ke 64x64 dengan interpolasi area (PIL BOX = cv2.INTER_AREA), lalu / 255.
    Melempar PIL.UnidentifiedImageError / OSError jika file rusak.
    """
    img = Image.open(io.BytesIO(data))
    img.load()
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    kiri, atas = (w - s) // 2, (h - s) // 2
    kecil = img.crop((kiri, atas, kiri + s, atas + s)).resize((ukuran, ukuran), Image.Resampling.BOX)
    x = np.asarray(kecil, dtype=np.float32) / 255.0
    return img, x


def prediksi_gambar(model, meta: dict, x: np.ndarray, top: int = 3) -> pd.DataFrame:
    probs = np.asarray(model(x[None], training=False))[0]
    urut = np.argsort(probs)[::-1][:top]
    return pd.DataFrame({"kelas": [meta["label_id"][i] for i in urut],
                         "peluang": [float(probs[i]) for i in urut]})
