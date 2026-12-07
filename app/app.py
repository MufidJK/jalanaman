"""JalanAman: aplikasi demo Soal 6 (UAS AIC01 Machine Learning, Kelompok 5).

Jalankan dari folder repo:  streamlit run app/app.py
Model dibaca dari app/models/ (path relatif terhadap file ini, lihat inti.py).
"""
import numpy as np
import streamlit as st
from PIL import UnidentifiedImageError

import inti

st.set_page_config(page_title="JalanAman – keselamatan jalan", page_icon=":material/traffic:",
                   layout="wide")


# ================================================================ pemuatan model (di-cache)
@st.cache_resource(show_spinner="Memuat model klasifikasi…")
def model_klasifikasi():
    return inti.muat_klasifikasi()


@st.cache_resource(show_spinner="Memuat model segmentasi…")
def model_klaster():
    return inti.muat_klaster()


@st.cache_resource(show_spinner="Memuat aturan asosiasi…")
def data_aturan():
    return inti.muat_aturan()


@st.cache_resource(show_spinner="Memuat model CNN (TensorFlow, ±10 detik pertama kali)…")
def model_cnn():
    return inti.muat_cnn()


def muat_aman(fungsi, nama_file):
    """Panggil fungsi pemuat; jika gagal tampilkan st.error dan kembalikan None (tidak crash)."""
    try:
        return fungsi()
    except FileNotFoundError:
        st.error(f"File model `{nama_file}` tidak ditemukan di folder `app/models/`. "
                 "Jalankan ulang notebook yang menyimpannya, lalu muat ulang halaman ini.",
                 icon=":material/error:", title="Model tidak ditemukan")
    except Exception as e:  # noqa: BLE001 - pesan ramah untuk semua kegagalan muat
        st.error(f"File `{nama_file}` ada, tetapi gagal dimuat ({type(e).__name__}: {e}). "
                 "Pastikan versi paket sama dengan `app/requirements.txt`.",
                 icon=":material/error:", title="Model gagal dimuat")
    return None


def angka(x, desimal=2):
    """Format angka gaya Indonesia: 0,57 dan 1.823."""
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# ================================================================ kepala halaman
st.title("JalanAman")
st.subheader("Sistem cerdas keselamatan jalan — Kelompok 5", anchor=False)
with st.container(horizontal=True, vertical_alignment="center"):
    st.badge("Prototipe akademik", icon=":material/school:", color="yellow")
    st.caption("Data: kecelakaan lalu lintas Inggris STATS19 2024 dan foto rintangan ROD. "
               "Hasil aplikasi ini bukan keputusan resmi.")

st.markdown(
    "**Cara pakai:** pilih salah satu tab di bawah. "
    "**Prediksi risiko & segmen**: isi kondisi jalan dan data pengemudi, lalu tekan tombol. "
    "**Kombinasi faktor**: pilih kondisi untuk melihat kombinasi yang sering muncul bersama. "
    "**Kenali rintangan**: unggah foto satu objek di jalan."
)

tab1, tab2, tab3 = st.tabs([":material/speed: Prediksi risiko & segmen",
                            ":material/hub: Kombinasi faktor",
                            ":material/photo_camera: Kenali rintangan"])

# ================================================================ TAB 1
with tab1:
    klf = muat_aman(model_klasifikasi, "klasifikasi.pkl / klasifikasi_fitur.json")
    kls = muat_aman(model_klaster, "klaster.pkl")

    if klf and kls:
        model_svm, meta = klf
        fitur = {f["nama"]: f for f in meta["fitur"]}
        # Nilai awal yang umum (kota, siang, cerah) agar formulir langsung bisa dicoba.
        bawaan = {"speed_limit": 30, "hour": 17, "number_of_vehicles": 2, "light_conditions": 1,
                  "weather_conditions": 1, "road_surface_conditions": 1, "urban_or_rural_area": 1,
                  "road_type": 6, "day_of_week": 2}
        batas = kls["batas_input"]

        st.write("Isi kedua bagian, lalu tekan **Lihat hasil**. Bagian pertama memperkirakan "
                 "risiko kecelakaan berat dari kondisi jalan (model SVM, Soal 2). Bagian kedua "
                 "menentukan segmen pengemudi & kendaraan (K-Means, Soal 3).")

        with st.form("form_prediksi", border=False):
            with st.container(border=True):
                st.markdown("#### :material/add_road: Kondisi jalan & waktu")
                urutan_tampil = ["speed_limit", "urban_or_rural_area", "road_type",
                                 "light_conditions", "weather_conditions", "road_surface_conditions",
                                 "hour", "day_of_week", "number_of_vehicles"]
                kolom = st.columns(3)
                nilai_jalan = {}
                for i, nama in enumerate(urutan_tampil):
                    f = fitur[nama]
                    kode = [v["kode"] for v in f["nilai"]]
                    label = {v["kode"]: v["label"] for v in f["nilai"]}
                    with kolom[i % 3]:
                        nilai_jalan[nama] = st.selectbox(
                            f["label"], kode, index=kode.index(bawaan[nama]),
                            format_func=label.get, key=f"in_{nama}")

            with st.container(border=True):
                st.markdown("#### :material/person: Pengemudi & kendaraan")
                k1, k2, k3 = st.columns(3)
                usia = k1.number_input(
                    f"Usia pengemudi (tahun, {batas['age_of_driver'][0]}–{batas['age_of_driver'][1]})",
                    min_value=batas["age_of_driver"][0], max_value=batas["age_of_driver"][1],
                    value=None, step=1, placeholder="contoh: 35", key="in_usia")
                umur_kend = k2.number_input(
                    f"Usia kendaraan (tahun, {batas['age_of_vehicle'][0]}–{batas['age_of_vehicle'][1]})",
                    min_value=batas["age_of_vehicle"][0], max_value=batas["age_of_vehicle"][1],
                    value=None, step=1, placeholder="contoh: 5", key="in_umur_kend")
                cc = k3.number_input(
                    f"Kapasitas mesin (cc, {batas['engine_capacity_cc'][0]}–{batas['engine_capacity_cc'][1]:,})",
                    min_value=batas["engine_capacity_cc"][0], max_value=batas["engine_capacity_cc"][1],
                    value=None, step=50, placeholder="contoh: 1500 (mobil) / 125 (motor)",
                    key="in_cc")

            kirim = st.form_submit_button("Lihat hasil", type="primary", icon=":material/search:",
                                          key="kirim")

        if kirim:
            nilai_pengemudi = {"age_of_driver": usia, "age_of_vehicle": umur_kend,
                               "engine_capacity_cc": cc}
            st.session_state["hasil_t1"] = (dict(nilai_jalan), nilai_pengemudi)

        if "hasil_t1" in st.session_state:
            nilai_jalan, nilai_pengemudi = st.session_state["hasil_t1"]
            kesalahan = inti.cek_batas(kls, nilai_pengemudi)
            if kesalahan:
                st.warning("\n".join(f"- {p}" for p in kesalahan) +
                           "\n\nLengkapi bagian **Pengemudi & kendaraan**, lalu tekan **Lihat hasil** lagi.",
                           icon=":material/edit_note:", title="Data belum lengkap")
            else:
                h_r = inti.prediksi_risiko(model_svm, meta, nilai_jalan)
                h_s = inti.prediksi_segmen(kls, nilai_pengemudi)
                kiri, kanan = st.columns(2, gap="large")

                with kiri, st.container(border=True, height="stretch"):
                    st.markdown("##### Risiko kecelakaan berat")
                    tinggi = h_r["berat"]
                    st.metric("Risiko kecelakaan berat", "TINGGI" if tinggi else "RENDAH",
                              label_visibility="collapsed")
                    skor_tampil = float(np.clip(h_r["skor"], -2, 2))
                    st.echarts_chart(
                        {"series": [{
                            "type": "gauge", "min": -2, "max": 2, "splitNumber": 4,
                            "startAngle": 180, "endAngle": 0, "radius": "95%", "center": ["50%", "70%"],
                            "axisLine": {"lineStyle": {"width": 16,
                                                       "color": [[0.5, "#C9C9C9"], [1, "#B91C1C"]]}},
                            "pointer": {"itemStyle": {"color": "#141414"}, "width": 5},
                            "axisTick": {"show": False},
                            "splitLine": {"length": 10},
                            "axisLabel": {"distance": 22},
                            "title": {"offsetCenter": [0, "28%"], "fontSize": 12},
                            "detail": {"offsetCenter": [0, "-12%"], "fontSize": 20,
                                       "formatter": "{value}"},
                            "data": [{"value": round(skor_tampil, 2),
                                      "name": "skor model (kanan 0 = Berat)"}],
                        }]},
                        height=230,
                        alt=f"Skor keputusan model {angka(h_r['skor'])}; "
                            f"{'di atas' if tinggi else 'di bawah'} batas 0, risiko "
                            f"{'tinggi' if tinggi else 'rendah'}",
                    )
                    st.caption(
                        f"Skor keputusan SVM: **{angka(h_r['skor'])}** (lebih dari 0 = mirip kecelakaan "
                        "berat; ini skor, bukan peluang). Di data uji, model menangkap "
                        f"**{angka(inti.UJI_SVM['recall'])}** kecelakaan berat (recall) dan hanya "
                        f"**{angka(inti.UJI_SVM['precision'])}** dari peringatan TINGGI yang benar-benar "
                        "berat (precision, ±3 dari 10). Gunakan sebagai alat bantu penyaringan "
                        "untuk memprioritaskan pengawasan, bukan vonis.")

                with kanan, st.container(border=True, height="stretch"):
                    st.markdown("##### Segmen pengemudi & kendaraan")
                    st.markdown(f"### {h_s['nama']}")
                    st.metric(
                        "Kecelakaan berat di segmen ini", f"{angka(h_s['persen_berat'])}%",
                        delta=f"{'+' if h_s['selisih'] > 0 else ''}{angka(h_s['selisih'])} poin dari rata-rata per kendaraan: "
                              f"{angka(inti.PERSEN_BERAT_KESELURUHAN)}%",
                        delta_color="inverse", border=False)
                    st.info(h_s["aksi"], icon=":material/campaign:", title="Aksi yang disarankan")
                    if nilai_pengemudi["engine_capacity_cc"] >= 3000:
                        st.warning("Kapasitas mesin ≥ 3.000 cc biasanya truk atau bus. Kendaraan besar "
                                   "tidak punya segmen khusus, jadi hasil segmen ini kurang tepat.",
                                   icon=":material/local_shipping:")
                    st.caption("Catatan: truk dan bus (3,6% data) tidak punya segmen sendiri; mereka "
                               "ikut masuk segmen lain, terutama \"Pengemudi senior\".")

                if nilai_jalan["light_conditions"] == 1 and nilai_jalan["hour"] in (0, 1, 2, 3, 4, 22, 23):
                    st.caption(":material/info: Kombinasi \"siang hari\" dengan jam malam tidak lazim; "
                               "periksa kembali isian Kondisi cahaya dan Jam kejadian.")
        else:
            st.caption("Hasil akan muncul di sini setelah tombol **Lihat hasil** ditekan.")

# ================================================================ TAB 2
with tab2:
    aturan = muat_aman(data_aturan, "aturan.csv")
    if aturan is not None:
        st.write("Pilih kondisi yang ingin dicek (maksimal satu per kelompok). Aplikasi menampilkan "
                 "kombinasi faktor dari 100.927 kecelakaan (FP-Growth, Soal 4) yang **syaratnya "
                 "semua ada di pilihan Anda**, diurutkan dari lift tertinggi.")
        with st.expander("Arti support, confidence, dan lift", icon=":material/help:"):
            st.markdown(
                "- **Support**: seberapa sering kombinasi ini terjadi dari semua kecelakaan.\n"
                "- **Confidence**: jika syaratnya terjadi, seberapa sering hasilnya ikut terjadi.\n"
                "- **Lift**: berapa kali lebih sering dari biasanya. Lift 1,4 = 1,4× lebih sering "
                "daripada rata-rata; lift ≈ 1 berarti tidak ada hubungan.")

        grup = inti.item_kondisi(aturan)
        dipilih = set()
        with st.container(border=True):
            kol = st.columns(2, gap="medium")
            for i, (awalan, items) in enumerate(grup.items()):
                with kol[i % 2]:
                    pilih = st.pills(inti.KATEGORI_ATURAN[awalan], items,
                                     format_func=lambda s: s.split(": ", 1)[1], key=f"p_{awalan}")
                    if pilih:
                        dipilih.add(pilih)

        tampil_semua = st.toggle("Tampilkan juga aturan tidak informatif (struktural atau lift ≈ 1)",
                                 key="toggle_semua")

        if not dipilih:
            st.info("Pilih minimal satu kondisi di atas, misalnya **Area: Desa** dan **Cahaya: Gelap "
                    "tanpa lampu**.", icon=":material/touch_app:")
        else:
            hasil = inti.cari_aturan(aturan, dipilih, tampil_semua)
            st.markdown("**Kondisi dipilih:** " + ", ".join(sorted(dipilih)))
            if hasil.empty:
                st.info("Belum ada kombinasi yang cukup sering untuk semua kondisi ini. Coba hapus "
                        "satu kondisi, atau aktifkan pilihan aturan tidak informatif.",
                        icon=":material/search_off:", title="Tidak ada aturan yang cocok")
            else:
                berat = hasil[hasil["ke_berat"]]
                # Rata-rata % Berat di data asosiasi = confidence / lift dari aturan apa pun ke Berat.
                semua_berat = aturan[aturan["consequents"].eq(inti.ITEM_BERAT)]
                dasar = float((semua_berat["confidence"] / semua_berat["lift"]).median())

                with st.container(horizontal=True):
                    st.metric("Aturan cocok", len(hasil), border=True)
                    st.metric("Berujung Keparahan: Berat", len(berat), border=True)
                    st.metric("Rata-rata per kecelakaan", f"{angka(dasar * 100)}%", border=True)

                if not berat.empty and berat.iloc[0]["lift"] <= 1:
                    b = berat.iloc[0]
                    st.success(
                        f"Untuk **{b['antecedents']}**, {angka(b['confidence'] * 100, 1)}% kecelakaan "
                        f"berakibat berat, tidak lebih tinggi dari rata-rata per kecelakaan ({angka(dasar * 100, 1)}%; "
                        f"lift {angka(b['lift'])}).", icon=":material/shield:",
                        title="Kombinasi ini tidak menaikkan risiko berat")
                elif not berat.empty:
                    b = berat.iloc[0]
                    st.warning(
                        f"Jika **{b['antecedents']}**, maka {angka(b['confidence'] * 100, 1)}% kecelakaan "
                        f"berakibat berat, yaitu {angka(b['lift'])}× rata-rata per kecelakaan ({angka(dasar * 100, 1)}%). "
                        f"Terjadi pada {angka(b['n_kecelakaan'], 0)} kecelakaan.",
                        icon=":material/warning:", title="Kombinasi yang menaikkan risiko berat")

                tabel = hasil.assign(berujung_berat=np.where(hasil["ke_berat"], "Ya", ""))
                kolom_tampil = ["antecedents", "consequents", "support", "confidence", "lift",
                                "n_kecelakaan", "berujung_berat"] + (["catatan"] if tampil_semua else [])
                tabel = tabel[kolom_tampil]
                gaya = (tabel.style
                        .apply(lambda r: ["background-color: #FFE066; font-weight: 600"
                                          if r["berujung_berat"] == "Ya" else ""] * len(r), axis=1)
                        .format({"support": lambda v: f"{angka(v * 100)}%",
                                 "confidence": lambda v: f"{angka(v * 100, 1)}%",
                                 "lift": lambda v: angka(v), "n_kecelakaan": lambda v: angka(v, 0)}))
                st.dataframe(
                    gaya, hide_index=True, height=min(38 + 35 * len(tabel), 460),
                    column_config={
                        "antecedents": st.column_config.TextColumn("Jika (syarat)", width="large"),
                        "consequents": st.column_config.TextColumn("Maka (hasil)", width="medium"),
                        "support": "Support", "confidence": "Confidence", "lift": "Lift",
                        "n_kecelakaan": "Jumlah kecelakaan",
                        "berujung_berat": st.column_config.TextColumn("Ke Berat?", width="small"),
                        "catatan": "Catatan",
                    },
                    alt=f"{len(hasil)} aturan cocok untuk kondisi yang dipilih, diurutkan dari lift tertinggi; "
                        f"{len(berat)} berujung kecelakaan berat (baris kuning)",
                )
                st.caption("Baris kuning dan kolom **Ke Berat? = Ya** menandai aturan yang hasilnya "
                           "Keparahan: Berat. Aturan yang hasilnya sudah Anda pilih tidak ditampilkan.")

        with st.container(border=True):
            st.markdown("##### :material/inventory_2: Rekomendasi paket penanganan")
            st.markdown(
                "- Paket 1 – Penerangan jalan desa: kecelakaan di jalan desa yang gelap tanpa lampu 1,41 kali "
                "lebih sering berakhir berat dibanding rata-rata (support 1,8%, confidence 35,1%). Aksi: lampu "
                "jalan, marka reflektif, rambu peringatan.\n"
                "- Paket 2 – Patroli akhir pekan di jalan 60 mph: kecelakaan di jalan 60 mph saat akhir pekan "
                "berakhir berat 40% (lift 1,61; 1.435 kecelakaan). Aksi: penegakan batas kecepatan dan patroli "
                "akhir pekan.")

# ================================================================ TAB 3
with tab3:
    st.write("Unggah foto yang **berfokus pada SATU objek** di jalan (misalnya satu orang, satu mobil, "
             "atau satu kerucut lalu lintas). Model CNN (Soal 5) menebak jenis rintangannya.")
    st.info("Model hanya mengenal 6 kelas: Orang, Mobil, Sepeda motor, Kerucut lalu lintas, "
            "Lubang got (manhole), dan Pohon. Objek lain (truk, bus, sepeda, hewan, dll.) tetap akan "
            "dipaksa masuk ke salah satu kelas ini.", icon=":material/info:", title="Perhatian")

    berkas = st.file_uploader("Foto rintangan (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                              key="unggah_foto", max_upload_size=20)
    if berkas is not None:
        try:
            gambar, x = inti.praproses_gambar(berkas.getvalue())
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("File ini tidak bisa dibaca sebagai gambar (rusak atau formatnya tidak didukung). "
                     "Coba unggah file JPG atau PNG lain.", icon=":material/broken_image:",
                     title="Gambar tidak valid")
        else:
            cnn = muat_aman(model_cnn, "cnn.keras / cnn_kelas.json")
            if cnn:
                model, meta_cnn = cnn
                top3 = inti.prediksi_gambar(model, meta_cnn, x)
                kiri, kanan = st.columns([1, 1.3], gap="large")
                with kiri:
                    st.image(gambar, caption="Foto yang diunggah", width="stretch",
                             alt=f"Foto yang diunggah; tebakan model: {top3['kelas'][0]}")
                    st.image((x * 255).astype("uint8"), caption="Yang dilihat model (64×64 piksel)",
                             width=128, alt="Versi kecil 64×64 piksel yang dimasukkan ke model")
                with kanan:
                    p1 = top3["peluang"][0]
                    if p1 < 0.5:
                        st.warning(f"Model tidak yakin. Tebakan teratas hanya {angka(p1 * 100, 1)}%. "
                                   "Coba foto yang lebih dekat dan berisi satu objek saja.",
                                   icon=":material/help:", title="Model tidak yakin")
                    else:
                        st.success(f"**{top3['kelas'][0]}** (keyakinan {angka(p1 * 100, 1)}%)",
                                   icon=":material/check_circle:", title="Tebakan model")
                    st.echarts_chart(
                        {"dataset": {"source": top3},
                         "grid": {"left": 150, "right": 60, "top": 10, "bottom": 30},
                         "xAxis": {"type": "value", "min": 0, "max": 1,
                                   "axisLabel": {"formatter": "percent"}},
                         "yAxis": {"type": "category", "inverse": True},
                         "tooltip": {"valueFormatter": "percent"},
                         "series": [{"type": "bar", "encode": {"x": "peluang", "y": "kelas"},
                                     "label": {"show": True, "position": "right",
                                               "formatter": "percent"}}]},
                        height=200,
                        alt="Tiga tebakan teratas: " + ", ".join(
                            f"{k} {angka(p * 100, 1)}%" for k, p in zip(top3["kelas"], top3["peluang"])),
                    )
                    st.caption(f"Akurasi model di data uji: {angka(meta_cnn['akurasi_test'] * 100, 1)}% "
                               "(foto crop yang berpusat pada objek). Foto dari kamera biasa bisa "
                               "lebih sulit: foto dipotong persegi di tengah sebelum diperkecil.")
    else:
        st.caption("Belum ada foto. Format yang diterima: JPG, JPEG, PNG (maks. 20 MB).")
