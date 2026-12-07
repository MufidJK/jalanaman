"""Uji antarmuka JalanAman dengan streamlit.testing (tanpa browser). Kelompok 5, Mufid.

Jalankan dari folder repo:   python app/tests/uji_app.py [foto.jpg]
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def baru():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def teks(at):
    """Semua teks yang tampil (markdown, caption, alert, metric) untuk dicetak."""
    out = []
    for jenis in ("warning", "success", "info", "error"):
        out += [f"[{jenis}] {e.value}" for e in getattr(at, jenis)]
    out += [f"[metric] {m.label}: {m.value} {m.delta or ''}" for m in at.metric]
    return out


print("== Muat awal ==")
at = baru()
print("judul:", at.title[0].value, "| tab:", [t.label for t in at.tabs])

print("\n== Tab 1: formulir dikirim tanpa data pengemudi (validasi) ==")
at.form_submit_button(key="kirim").click().run()
assert not at.exception
print([w for w in teks(at) if w.startswith("[warning]")])

skenario = {
    "A desa 60 mph malam akhir pekan": dict(in_speed_limit=60, in_urban_or_rural_area=2, in_road_type=6,
                                            in_light_conditions=6, in_weather_conditions=1,
                                            in_road_surface_conditions=1, in_hour=23, in_day_of_week=7,
                                            in_number_of_vehicles=1, in_usia=19, in_umur_kend=3, in_cc=125),
    "B kota 30 mph siang hari kerja": dict(in_speed_limit=30, in_urban_or_rural_area=1, in_road_type=6,
                                           in_light_conditions=1, in_weather_conditions=1,
                                           in_road_surface_conditions=1, in_hour=10, in_day_of_week=3,
                                           in_number_of_vehicles=2, in_usia=72, in_umur_kend=8, in_cc=1600),
}
for nama, nilai in skenario.items():
    print(f"\n== Tab 1: skenario {nama} ==")
    for k, v in nilai.items():
        at.get_by_key(k).set_value(v)
    at.form_submit_button(key="kirim").click().run()
    assert not at.exception, at.exception
    for w in teks(at):
        if w.startswith(("[metric]", "[info]", "[warning]")) and "6 kelas" not in w:
            print(" ", w[:200])
    print("  segmen:", [m.value for m in at.markdown if m.value.startswith("### ")])

print("\n== Tab 2: pilih Desa + Gelap tanpa lampu ==")
at.get_by_key("p_Area").set_value("Area: Desa")
at.get_by_key("p_Cahaya").set_value("Cahaya: Gelap tanpa lampu").run()
assert not at.exception
df = at.dataframe[0].value
print("  baris tabel:", len(df), "| metrik:", [(m.label, m.value) for m in at.metric][-3:])
print("  ", [w[:200] for w in teks(at) if w.startswith("[warning]")])

print("\n== Tab 2: toggle aturan tidak informatif ==")
at.toggle(key="toggle_semua").set_value(True).run()
print("  baris tabel:", len(at.dataframe[0].value), "| kolom:", list(at.dataframe[0].value.columns))

print("\n== Tab 2: tidak ada aturan cocok ==")
at.toggle(key="toggle_semua").set_value(False)
at.get_by_key("p_Area").set_value(None)
at.get_by_key("p_Cahaya").set_value(None)
at.get_by_key("p_Cuaca").set_value("Cuaca: Hujan berangin kencang")
at.get_by_key("p_Hari").set_value("Hari: Hari kerja").run()
assert not at.exception
print("  ", [w for w in teks(at) if "Tidak ada" in w or "Belum ada" in w])

print("\n== Tab 3: file rusak ==")
at.file_uploader(key="unggah_foto").upload("rusak.jpg", b"bukan gambar").run()
assert not at.exception
print("  ", [e.value for e in at.error])

if len(sys.argv) > 1:
    for f in sys.argv[1:]:
        print(f"\n== Tab 3: unggah {Path(f).name} ==")
        at = baru()
        at.file_uploader(key="unggah_foto").upload(Path(f).name, Path(f).read_bytes()).run(timeout=180)
        assert not at.exception, at.exception
        print("  ", [w[:160] for w in teks(at) if w.startswith(("[success]", "[warning]"))])

print("\nSELESAI: tidak ada exception di semua alur.")
