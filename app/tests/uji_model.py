"""Uji cepat semua model JalanAman (tanpa Streamlit). Kelompok 5, Mufid.

Jalankan dari folder repo:   python app/tests/uji_model.py [folder_foto_demo]
Memuat setiap model di app/models/ dan menjalankan satu atau lebih prediksi per tab.
Jika data/rod_crops_64.npz ada, CNN juga diuji pada crop test (diperbesar ke 256 px dulu,
seperti foto unggahan) dan hasilnya dibandingkan dengan prediksi langsung pada crop 64x64.
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inti  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def judul(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ------------------------------------------------------------------ Tab 1
judul("TAB 1a: klasifikasi risiko (SVM, Soal 2)")
svm, meta = inti.muat_klasifikasi()
print("model:", meta["model"], "| sklearn", meta["sklearn_version"])
label = {f["nama"]: {v["kode"]: v["label"] for v in f["nilai"]} for f in meta["fitur"]}
skenario_jalan = {
    "A. Desa 60 mph, gelap tanpa lampu, Sabtu 23:00, 1 kendaraan": dict(
        speed_limit=60, hour=23, number_of_vehicles=1, light_conditions=6, weather_conditions=1,
        road_surface_conditions=1, urban_or_rural_area=2, road_type=6, day_of_week=7),
    "B. Kota 30 mph, siang, Selasa 10:00, 2 kendaraan": dict(
        speed_limit=30, hour=10, number_of_vehicles=2, light_conditions=1, weather_conditions=1,
        road_surface_conditions=1, urban_or_rural_area=1, road_type=6, day_of_week=3),
}
for nama, nilai in skenario_jalan.items():
    h = inti.prediksi_risiko(svm, meta, nilai)
    print(f"{nama}\n   skor = {h['skor']:+.4f} -> Risiko kecelakaan berat: {'TINGGI' if h['berat'] else 'RENDAH'}")

judul("TAB 1b: segmen pengemudi & kendaraan (K-Means, Soal 3)")
kls = inti.muat_klaster()
print("batas input:", kls["batas_input"])
skenario_segmen = {
    "Pengendara motor muda (19 th, motor 3 th, 125 cc)": dict(age_of_driver=19, age_of_vehicle=3, engine_capacity_cc=125),
    "Pengemudi senior (72 th, mobil 8 th, 1.600 cc)": dict(age_of_driver=72, age_of_vehicle=8, engine_capacity_cc=1600),
    "Dewasa muda, mobil tua (28 th, mobil 15 th, 1.400 cc)": dict(age_of_driver=28, age_of_vehicle=15, engine_capacity_cc=1400),
    "Truk (45 th, 4 th, 12.000 cc)": dict(age_of_driver=45, age_of_vehicle=4, engine_capacity_cc=12000),
}
for nama, nilai in skenario_segmen.items():
    s = inti.prediksi_segmen(kls, nilai)
    print(f"{nama}\n   klaster {s['klaster']}: {s['nama']} | % Berat {s['persen_berat']:.2f}% "
          f"({s['selisih']:+.2f} poin vs {inti.PERSEN_BERAT_KESELURUHAN}%)\n   aksi: {s['aksi']}")
print("validasi kosong     :", inti.cek_batas(kls, dict(age_of_driver=None, age_of_vehicle=5, engine_capacity_cc=1500)))
print("validasi luar batas :", inti.cek_batas(kls, dict(age_of_driver=12, age_of_vehicle=50, engine_capacity_cc=1500)))

# ------------------------------------------------------------------ Tab 2
judul("TAB 2: aturan asosiasi (Soal 4)")
aturan = inti.muat_aturan()
print("jumlah aturan:", len(aturan), "| tidak informatif:", int((aturan.struktural | aturan.lift_mendekati_1).sum()))
print("kategori pilihan:", {k: len(v) for k, v in inti.item_kondisi(aturan).items()})
skenario_aturan = {
    "A. Desa + Gelap tanpa lampu": {"Area: Desa", "Cahaya: Gelap tanpa lampu"},
    "B. 60 mph + Akhir pekan + Kendaraan tunggal": {"Batas: 60 mph", "Hari: Akhir pekan", "Kendaraan: Tunggal"},
    "C. Kota + Siang + Hari kerja": {"Area: Kota", "Cahaya: Siang hari", "Hari: Hari kerja"},
    "D. (tidak cocok) Hujan berangin kencang + Hari kerja": {"Cuaca: Hujan berangin kencang", "Hari: Hari kerja"},
}
kol = ["antecedents", "consequents", "support", "confidence", "lift", "n_kecelakaan"]
for nama, dipilih in skenario_aturan.items():
    h = inti.cari_aturan(aturan, dipilih)
    h_semua = inti.cari_aturan(aturan, dipilih, tampilkan_tidak_informatif=True)
    print(f"\n{nama}: {len(h)} aturan informatif ({len(h_semua)} jika semua ditampilkan), "
          f"{int(h['ke_berat'].sum())} berujung Keparahan: Berat")
    if len(h):
        print(h[kol].head(5).round(4).to_string(index=False))
        b = h[h["ke_berat"]]
        if len(b):
            print("   aturan Berat teratas:", b.iloc[0]["antecedents"], "->", b.iloc[0]["consequents"],
                  f"conf {b.iloc[0]['confidence']:.4f}, lift {b.iloc[0]['lift']:.4f}, n {b.iloc[0]['n_kecelakaan']}")

# ------------------------------------------------------------------ Tab 3
judul("TAB 3: CNN rintangan (Soal 5)")
cnn, meta_cnn = inti.muat_cnn()
print("kelas:", meta_cnn["label_id"], "| akurasi test", meta_cnn["akurasi_test"])


def ke_png(arr, sisi=256):
    buf = io.BytesIO()
    Image.fromarray(arr).resize((sisi, sisi), Image.Resampling.NEAREST).save(buf, "PNG")
    return buf.getvalue()


npz = REPO / "data" / "rod_crops_64.npz"
if npz.exists():
    d = np.load(npz, allow_pickle=True)
    idx_test = np.where(d["is_test"])[0]
    rng = np.random.default_rng(5)
    cocok = 0
    for k in range(6):
        i = rng.choice(idx_test[d["y"][idx_test] == k])
        _, x = inti.praproses_gambar(ke_png(d["X"][i]))
        top = inti.prediksi_gambar(cnn, meta_cnn, x)
        langsung = np.asarray(cnn(d["X"][i][None] / 255.0, training=False))[0]
        sama = meta_cnn["label_id"][int(langsung.argmax())] == top["kelas"][0]
        cocok += sama
        print(f"crop test #{i} (label asli: {meta_cnn['label_id'][k]}): "
              + ", ".join(f"{a} {p:.3f}" for a, p in zip(top["kelas"], top["peluang"]))
              + f" | sama dengan prediksi langsung: {sama}")
    print(f"praproses aplikasi konsisten dengan notebook: {cocok}/6")
else:
    print("data/rod_crops_64.npz tidak ada -> uji crop dilewati")

try:
    inti.praproses_gambar(b"ini bukan gambar")
    print("file rusak: TIDAK terdeteksi (salah)")
except Exception as e:  # noqa: BLE001
    print(f"file rusak terdeteksi dengan benar: {type(e).__name__}")

if len(sys.argv) > 1:
    for f in sorted(Path(sys.argv[1]).glob("*.jpg")):
        img, x = inti.praproses_gambar(f.read_bytes())
        top = inti.prediksi_gambar(cnn, meta_cnn, x)
        print(f"{f.name} ({img.size[0]}x{img.size[1]}): "
              + ", ".join(f"{a} {p:.3f}" for a, p in zip(top["kelas"], top["peluang"]))
              + ("  -> Model tidak yakin" if top["peluang"][0] < 0.5 else ""))

print("\nSELESAI: semua model termuat dan memberi prediksi.")
