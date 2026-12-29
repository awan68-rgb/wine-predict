"""Terroir - penyaring awal kualitas wine Vinho Verde.

Jalankan:  streamlit run app.py
Butuh file model_kualitas_wine.joblib di folder yang sama.
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='18' fill='#03172f'/>"
    "<rect x='14' y='16' width='36' height='10' rx='2' fill='#f4e0b5'/>"
    "<rect x='23' y='16' width='12' height='34' rx='2' fill='#f4e0b5'/>"
    "<rect x='40' y='40' width='10' height='10' rx='2' fill='#f03a2a'/>"
    "</svg>"
)

st.set_page_config(page_title="Terroir - Penyaring Awal Kualitas Wine", page_icon=FAVICON_SVG,
                   layout="wide", initial_sidebar_state="auto")

# ---------------------------------------------------------------------------
# Warna dan data referensi (diambil dari variabel desain Figma dan dataset)
# ---------------------------------------------------------------------------
LATAR, KARTU, BIRU, MERAH = "#f4e0b5", "#faedcb", "#03172f", "#f03a2a"
GARIS = "rgba(27,51,80,0.12)"

STATS = {'korelasi': {'alcohol': 0.47,
              'chlorides': -0.2,
              'citric acid': 0.1,
              'density': -0.33,
              'fixed acidity': -0.08,
              'free sulfur dioxide': 0.05,
              'pH': 0.04,
              'residual sugar': -0.06,
              'sulphates': 0.04,
              'total sulfur dioxide': -0.05,
              'volatile acidity': -0.27},
 'max': {'alcohol': 14.9,
         'chlorides': 0.611,
         'citric acid': 1.66,
         'density': 1.03898,
         'fixed acidity': 15.9,
         'free sulfur dioxide': 289.0,
         'pH': 4.01,
         'residual sugar': 65.8,
         'sulphates': 2.0,
         'total sulfur dioxide': 440.0,
         'volatile acidity': 1.58},
 'mean': {'red': {'alcohol': 10.4323,
                  'chlorides': 0.0881,
                  'citric acid': 0.2723,
                  'density': 0.9967,
                  'fixed acidity': 8.3106,
                  'free sulfur dioxide': 15.8933,
                  'pH': 3.3098,
                  'residual sugar': 2.5234,
                  'sulphates': 0.6587,
                  'total sulfur dioxide': 46.826,
                  'volatile acidity': 0.5295},
          'white': {'alcohol': 10.5894,
                    'chlorides': 0.0459,
                    'citric acid': 0.3343,
                    'density': 0.9938,
                    'fixed acidity': 6.8393,
                    'free sulfur dioxide': 34.8892,
                    'pH': 3.1955,
                    'residual sugar': 5.9148,
                    'sulphates': 0.4904,
                    'total sulfur dioxide': 137.1935,
                    'volatile acidity': 0.2805}},
 'mean_baik': {'red': {'alcohol': 11.5528,
                       'chlorides': 0.076,
                       'citric acid': 0.3729,
                       'density': 0.996,
                       'fixed acidity': 8.8201,
                       'free sulfur dioxide': 13.9728,
                       'pH': 3.2886,
                       'residual sugar': 2.7038,
                       'sulphates': 0.7456,
                       'total sulfur dioxide': 35.3587,
                       'volatile acidity': 0.4059},
               'white': {'alcohol': 11.5777,
                         'chlorides': 0.0374,
                         'citric acid': 0.3289,
                         'density': 0.992,
                         'fixed acidity': 6.691,
                         'free sulfur dioxide': 34.1291,
                         'pH': 3.23,
                         'residual sugar': 4.606,
                         'sulphates': 0.4999,
                         'total sulfur dioxide': 122.0133,
                         'volatile acidity': 0.269}},
 'median_grup': {'red_baik': {'alcohol': 11.6,
                              'chlorides': 0.0715,
                              'citric acid': 0.4,
                              'density': 0.9957,
                              'fixed acidity': 8.7,
                              'free sulfur dioxide': 11.0,
                              'pH': 3.27,
                              'residual sugar': 2.3,
                              'sulphates': 0.74,
                              'total sulfur dioxide': 26.5,
                              'volatile acidity': 0.37},
                 'red_biasa': {'alcohol': 10.0,
                               'chlorides': 0.08,
                               'citric acid': 0.24,
                               'density': 0.9968,
                               'fixed acidity': 7.8,
                               'free sulfur dioxide': 14.0,
                               'pH': 3.31,
                               'residual sugar': 2.2,
                               'sulphates': 0.6,
                               'total sulfur dioxide': 40.0,
                               'volatile acidity': 0.54},
                 'white_baik': {'alcohol': 11.6333,
                                'chlorides': 0.036,
                                'citric acid': 0.32,
                                'density': 0.9916,
                                'fixed acidity': 6.7,
                                'free sulfur dioxide': 33.0,
                                'pH': 3.23,
                                'residual sugar': 3.2,
                                'sulphates': 0.48,
                                'total sulfur dioxide': 120.0,
                                'volatile acidity': 0.255},
                 'white_biasa': {'alcohol': 10.1,
                                 'chlorides': 0.044,
                                 'citric acid': 0.32,
                                 'density': 0.9941,
                                 'fixed acidity': 6.8,
                                 'free sulfur dioxide': 33.0,
                                 'pH': 3.18,
                                 'residual sugar': 5.2,
                                 'sulphates': 0.47,
                                 'total sulfur dioxide': 138.5,
                                 'volatile acidity': 0.27}},
 'min': {'alcohol': 8.0,
         'chlorides': 0.009,
         'citric acid': 0.0,
         'density': 0.98711,
         'fixed acidity': 3.8,
         'free sulfur dioxide': 1.0,
         'pH': 2.72,
         'residual sugar': 0.6,
         'sulphates': 0.22,
         'total sulfur dioxide': 6.0,
         'volatile acidity': 0.08},
 'p5': {'alcohol': 9.0,
        'chlorides': 0.028,
        'citric acid': 0.04,
        'density': 0.9898495,
        'fixed acidity': 5.6,
        'free sulfur dioxide': 6.0,
        'pH': 2.98,
        'residual sugar': 1.1,
        'sulphates': 0.35,
        'total sulfur dioxide': 19.0,
        'volatile acidity': 0.16},
 'p95': {'alcohol': 12.7,
         'chlorides': 0.104,
         'citric acid': 0.56,
         'density': 0.9991610000000001,
         'fixed acidity': 9.8,
         'free sulfur dioxide': 61.0,
         'pH': 3.5,
         'residual sugar': 14.4,
         'sulphates': 0.7905000000000019,
         'total sulfur dioxide': 206.0,
         'volatile acidity': 0.68},
 'sd': {'red': {'alcohol': 1.08207,
                'chlorides': 0.04938,
                'citric acid': 0.19554,
                'density': 0.00187,
                'fixed acidity': 1.73699,
                'free sulfur dioxide': 10.44727,
                'pH': 0.15504,
                'residual sugar': 1.35231,
                'sulphates': 0.17067,
                'total sulfur dioxide': 33.40895,
                'volatile acidity': 0.18303},
        'white': {'alcohol': 1.21708,
                  'chlorides': 0.0231,
                  'citric acid': 0.12245,
                  'density': 0.0029,
                  'fixed acidity': 0.86686,
                  'free sulfur dioxide': 17.21002,
                  'pH': 0.15155,
                  'residual sugar': 4.86165,
                  'sulphates': 0.11352,
                  'total sulfur dioxide': 43.12907,
                  'volatile acidity': 0.10344}}}

# Fitur: kunci kolom model -> (nama tampil, satuan, keterangan, step, format, bantuan, ikon)
FITUR = {
    "alcohol": ("Alkohol", "% vol", 0.1, "%.1f", "Kadar alkohol."),
    "density": ("Densitas", "g/cm³", 0.0001, "%.4f", "Berat jenis cairan."),
    "volatile acidity": ("Keasaman volatil", "g/L", 0.01, "%.2f", "Asam berbau cuka."),
    "chlorides": ("Klorida", "g/L", 0.001, "%.3f", "Kadar garam."),
    "fixed acidity": ("Keasaman tetap", "g/L", 0.1, "%.1f", "Asam yang tidak menguap."),
    "citric acid": ("Asam sitrat", "g/L", 0.01, "%.2f", "Memberi rasa segar."),
    "pH": ("pH", "pH", 0.01, "%.2f", "Makin kecil, makin asam."),
    "residual sugar": ("Gula sisa", "g/L", 0.1, "%.1f", "Gula setelah fermentasi."),
    "sulphates": ("Sulfat", "g/L", 0.01, "%.2f", "Pengawet dan penstabil."),
    "free sulfur dioxide": ("SO2 bebas", "mg/L", 1.0, "%.0f", "Pengawet yang masih aktif."),
    "total sulfur dioxide": ("SO2 total", "mg/L", 1.0, "%.0f", "Seluruh pengawet SO2."),
}
CEPAT = ["alcohol", "density", "volatile acidity", "chlorides"]
KELOMPOK = [
    ("Keasaman", ["fixed acidity", "volatile acidity", "citric acid", "pH"]),
    ("Gula dan mineral", ["residual sugar", "chlorides", "sulphates", "free sulfur dioxide", "total sulfur dioxide"]),
    ("Alkohol dan fisik", ["alcohol", "density"]),
]
GRAFIK = ["alcohol", "volatile acidity", "sulphates", "citric acid", "fixed acidity"]
JENIS = {"Merah": "red", "Putih": "white"}
HALAMAN = ["Beranda", "Prediksi", "Panduan Data"]

# Contoh wine: 4 angka pertama (alkohol, densitas, volatil, klorida) untuk
# "Merah berkualitas" mengikuti desain; selebihnya median kelompok dataset.
def _contoh(kel, **ubah):
    nilai = dict(STATS["median_grup"][kel])
    nilai.update(ubah)
    return nilai

CONTOH = {
    "Merah berkualitas": ("Merah", "Alkohol 11,8%, volatil rendah", _contoh(
        "red_baik", **{"alcohol": 11.8, "density": 0.9962, "volatile acidity": 0.36, "chlorides": 0.072,
                       "fixed acidity": 8.5, "citric acid": 0.40, "residual sugar": 2.4, "pH": 3.30, "sulphates": 0.75})),
    "Merah biasa": ("Merah", "Alkohol 9,8%, volatil tinggi", _contoh(
        "red_biasa", **{"alcohol": 9.8, "volatile acidity": 0.68})),
    "Putih berkualitas": ("Putih", "Alkohol 11,4%, volatil rendah", _contoh(
        "white_baik", **{"alcohol": 11.4})),
    "Putih biasa": ("Putih", "Alkohol 9,6%, gula lebih tinggi", _contoh(
        "white_biasa", **{"alcohol": 9.6, "residual sugar": 8.0, "density": 0.9950})),
}

PANDUAN = {
    "alcohol": ("Kadar alkohol hasil fermentasi gula anggur.",
                "Wine yang dinilai baik cenderung beralkohol lebih tinggi. Ini faktor paling berpengaruh pada model."),
    "fixed acidity": ("Asam yang tidak menguap, misalnya asam tartarat.", "Pengaruhnya kecil; memberi rasa segar dan struktur."),
    "volatile acidity": ("Asam yang menguap, terutama asam asetat (bau cuka).", "Terlalu tinggi menurunkan kualitas karena aroma dan rasa seperti cuka."),
    "citric acid": ("Asam alami dalam jumlah kecil.", "Sedikit meningkatkan kesegaran; pengaruhnya kecil."),
    "residual sugar": ("Gula yang tersisa setelah fermentasi.", "Pengaruhnya kecil; menentukan tingkat kemanisan wine."),
    "chlorides": ("Kadar garam dalam wine.", "Makin tinggi cenderung menurunkan peluang wine dinilai baik."),
    "free sulfur dioxide": ("SO2 yang masih aktif melindungi wine dari bakteri dan oksidasi.", "Pengaruhnya kecil jika berdiri sendiri."),
    "total sulfur dioxide": ("Jumlah SO2 bebas dan yang terikat.", "Terlalu tinggi bisa terasa pada aroma; pengaruhnya kecil."),
    "density": ("Berat jenis cairan, dipengaruhi alkohol dan gula.", "Densitas lebih rendah cenderung menyertai wine yang dinilai baik."),
    "pH": ("Tingkat keasaman keseluruhan (makin kecil, makin asam).", "Pengaruhnya kecil; wine umumnya bernilai pH 3–4."),
    "sulphates": ("Zat tambahan pengawet dan penstabil.", "Pada kadar wajar sedikit mendukung peluang dinilai baik."),
}

# ---------------------------------------------------------------------------
# Gaya (CSS) sesuai desain
# ---------------------------------------------------------------------------
def _svg(path, warna, ukuran=20):
    isi = f"<svg xmlns='http://www.w3.org/2000/svg' width='{ukuran}' height='{ukuran}' viewBox='0 0 24 24' fill='none' stroke='{warna}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{path}</svg>"
    return "url(\"data:image/svg+xml;utf8," + isi.replace("#", "%23") + "\")"

P_HOME = "<path d='M3 10.5 12 3l9 7.5'/><path d='M5 9.5V20h14V9.5'/>"
P_GAUGE = "<path d='M12 14l4-4'/><path d='M3.3 19a10 10 0 1 1 17.4 0'/>"
P_BOOK = "<path d='M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z'/><path d='M20 17v4H6.5A2.5 2.5 0 0 1 4 18.5'/>"
NAV_IKON = [P_HOME, P_GAUGE, P_BOOK]

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,800&family=Inter:wght@400;600;700&display=swap');
:root {{ --latar:{LATAR}; --kartu:{KARTU}; --biru:{BIRU}; --merah:{MERAH}; --garis:{GARIS};
  --bayangan:0 2px 8px rgba(27,51,80,0.10); }}
html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: var(--latar); color: var(--biru);
  font-family:'Inter',system-ui,sans-serif; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display:none !important; }}
[data-testid="stHeader"] {{ background:transparent; }}
@media (min-width: 801px) {{ [data-testid="stHeader"], [data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"] {{ display:none !important; }} }}
html {{ scroll-behavior:smooth; }}
.block-container {{ --pt:48px; --px:48px; max-width: 1160px; margin: 0 auto !important; padding: var(--pt) var(--px) 64px !important; }}
h1,h2,h3,.fraunces {{ font-family:'Fraunces',Georgia,serif !important; font-weight:700 !important; color:var(--biru); letter-spacing:-0.01em; }}
p, label, span, div {{ color: var(--biru); }}
/* Sidebar */
[data-testid="stSidebar"] {{ background: var(--kartu); border-right:1px solid var(--garis); min-width:200px !important; max-width:200px !important; width:200px !important; }}
[data-testid="stSidebar"] > div:first-child {{ padding: 24px 16px 20px; }}
[data-testid="stSidebarUserContent"] {{ padding-top:0 !important; }}
.logo {{ display:flex; align-items:center; gap:9px; padding:10px 12px; background:var(--kartu); border:1.35px solid var(--garis); border-radius:16px; margin-bottom:8px;
  transition:transform .25s ease, box-shadow .25s ease; }}
.logo:hover {{ transform:translateY(-1px); box-shadow:0 4px 12px rgba(27,51,80,0.12); }}
.logo .mono {{ position:relative; width:34px; height:34px; background:var(--biru); border-radius:12px; flex:none; transition:transform .35s cubic-bezier(.2,.8,.2,1); }}
.logo:hover .mono {{ transform:rotate(-6deg) scale(1.05); }}
.logo .mono i {{ position:absolute; display:block; background:var(--latar); border-radius:1px; }}
.logo .mono i.a {{ left:7px; top:8.5px; width:20px; height:5.2px; }}
.logo .mono i.b {{ left:11.8px; top:8.5px; width:6.2px; height:18px; }}
.logo .mono i.c {{ left:21.5px; top:21.5px; width:5.5px; height:5.5px; background:var(--merah); animation:kedipMerah 3s ease-in-out infinite; }}
.logo b {{ font-family:'Fraunces',Georgia,serif; font-size:21px; line-height:1.2; font-weight:600; letter-spacing:-0.01em; white-space:nowrap; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap:8px; display:flex; flex-direction:column; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{ position:relative; display:flex; align-items:center; gap:6px; width:168px;
  padding:16px 8px 16px 14px; border-radius:14px; cursor:pointer; margin:0; box-sizing:border-box; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {{ display:flex; align-items:center; gap:6px; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-weight:600; font-size:14px; line-height:1.4; margin:0; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]::before {{ content:""; width:20px; height:20px; flex:none; background-repeat:no-repeat; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background:var(--biru); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ color:var(--latar); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::after {{ content:""; position:absolute; left:-17px; top:0; bottom:0; width:4px; background:var(--biru); }}
"""
for _i, _p in enumerate(NAV_IKON, start=1):
    CSS += f"""
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-of-type({_i}) [data-testid="stRadioOption"]::before {{ background-image:{_svg(_p, BIRU)}; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-of-type({_i}) [data-testid="stRadioOption"][data-selected="true"]::before {{ background-image:{_svg(_p, LATAR)}; }}
"""
CSS += f"""
/* Hero */
.hero {{ position:relative; overflow:hidden; background:linear-gradient(135deg, #03172f 0%, #0a294e 50%, #03172f 100%); background-size:200% 200%;
  animation:naik .5s cubic-bezier(.2,.8,.2,1) both, gradasiHero 9s ease infinite; border-radius:14px; padding:32px; display:flex; flex-direction:column; gap:8px; margin-bottom:24px; }}
.hero::after {{ content:""; position:absolute; right:-40px; top:-40px; width:220px; height:220px; border-radius:50%;
  background:radial-gradient(circle, rgba(240,58,42,0.22) 0%, rgba(240,58,42,0) 70%); pointer-events:none; animation:apung 6s ease-in-out infinite; }}
.hero * {{ color:var(--latar); }}
.hero .kecil {{ font-weight:600; font-size:14px; line-height:1.4; }}
.hero h1 {{ font-size:42px; font-weight:800 !important; line-height:1.15; margin:0; padding:0; color:var(--latar) !important; }}
.hero p {{ font-size:16px; line-height:1.5; margin:0; }}
.chips {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:8px; }}
.chip {{ display:flex; align-items:center; gap:8px; background:var(--kartu); border-radius:99px; padding:8px 14px;
  animation:popMasuk .5s cubic-bezier(.2,.8,.2,1) both; transition:transform .2s ease, box-shadow .2s ease; }}
.chip:nth-child(1) {{ animation-delay:.08s; }}
.chip:nth-child(2) {{ animation-delay:.16s; }}
.chip:nth-child(3) {{ animation-delay:.24s; }}
.chip:hover {{ transform:translateY(-2px); box-shadow:0 4px 12px rgba(0,0,0,0.18); }}
.chip, .chip * {{ color:var(--biru) !important; font-weight:600; font-size:14px; }}
.chip svg {{ flex:none; }}
h2.bagian {{ font-size:20px; line-height:1.3; margin:0 0 12px; padding:0; }}
.judul-layar {{ font-size:clamp(42px, 5vw, 58px) !important; font-weight:800 !important; line-height:1.06 !important; margin:0 0 6px !important; padding:0 !important; text-align:center !important; letter-spacing:-0.025em !important; }}
.sub-layar {{ display:block; width:100%; font-size:16px !important; line-height:1.5; margin:0 auto 10px !important; padding:0 !important; opacity:.82; max-width:640px; text-align:center !important; }}
.kepala-layar {{ display:flex; flex-direction:column; align-items:center; text-align:center; gap:4px; margin-bottom:24px; }}
.kepala-kecil {{ display:inline-block; font-size:12px; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; color:var(--merah) !important;
  background:rgba(240,58,42,0.10); padding:5px 12px; border-radius:99px; margin-bottom:4px; }}
.kepala-garis {{ width:56px; height:4px; border-radius:99px; background:var(--merah); margin-top:2px; }}
/* Beranda & Panduan grid simetris */
.beranda-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:16px; margin-bottom:28px; align-items:stretch; }}
.kartu-info {{ height:100%; box-sizing:border-box; background:var(--kartu); border:1px solid var(--garis); border-radius:14px; box-shadow:var(--bayangan); padding:22px;
  display:flex; flex-direction:column; gap:10px; transition:transform .22s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease, border-color .22s ease;
  animation:naik .55s cubic-bezier(.2,.8,.2,1) both; }}
.kartu-info:nth-child(2) {{ animation-delay:.08s; }}
.kartu-info:nth-child(3) {{ animation-delay:.16s; }}
.kartu-info:hover {{ transform:translateY(-4px); box-shadow:0 8px 20px rgba(27,51,80,0.14); border-color:rgba(3,23,47,0.3); }}
.nomor-langkah {{ width:32px; height:32px; border-radius:10px; background:var(--biru); color:var(--latar) !important;
  display:flex; align-items:center; justify-content:center; font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:16px;
  transition:transform .28s cubic-bezier(.2,.8,.2,1), background .25s ease; }}
.kartu-info:hover .nomor-langkah {{ transform:scale(1.12) rotate(-6deg); background:var(--merah); }}
.kartu-info h3 {{ font-size:18px; margin:0; padding:0; }}
.kartu-info p {{ font-size:14px; line-height:1.5; margin:0; opacity:.88; }}
.contoh-kartu {{ height:126px; box-sizing:border-box; background:var(--kartu); border:1px solid var(--garis); border-radius:14px; box-shadow:var(--bayangan); padding:20px;
  display:flex; flex-direction:column; gap:8px; margin-bottom:10px; justify-content:space-between;
  transition:transform .22s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease, border-color .22s ease; }}
.contoh-kartu:hover {{ transform:translateY(-3px); box-shadow:0 8px 20px rgba(27,51,80,0.14); border-color:rgba(3,23,47,0.3); }}
.lencana-jenis {{ display:inline-flex; align-items:center; gap:6px; width:fit-content; padding:4px 10px; border-radius:99px; font-size:12px; font-weight:600;
  transition:transform .2s ease; }}
.contoh-kartu:hover .lencana-jenis {{ transform:scale(1.06); }}
.lencana-merah {{ background:rgba(240,58,42,0.14); color:#9c1c12 !important; }}
.lencana-putih {{ background:rgba(3,23,47,0.10); color:var(--biru) !important; }}
.contoh-kartu h3 {{ font-size:18px; margin:0; padding:0; }}
.contoh-kartu p {{ font-size:14px; margin:0; opacity:.82; }}
.ringkas-strip {{ background:var(--kartu); border:1px solid var(--garis); border-radius:14px; padding:20px 24px; box-shadow:var(--bayangan);
  display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:20px; margin-top:20px; align-items:center; }}
.ringkas-item {{ display:flex; flex-direction:column; gap:2px; text-align:center; padding:4px 8px; border-right:1px solid var(--garis); }}
.ringkas-item:last-child {{ border-right:0; }}
.ringkas-item .n {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:32px; line-height:1.15; color:var(--biru); }}
.ringkas-item .k {{ font-size:13px; opacity:.8; }}
.panduan-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px; align-items:start; }}
.panduan-grid details.zat {{ margin-bottom:0 !important; animation:naik .45s cubic-bezier(.2,.8,.2,1) both; }}
.panduan-grid details.zat:last-child:nth-child(odd) {{ grid-column:1 / -1; }}
@media (max-width: 800px) {{
  .beranda-grid, .ringkas-strip, .panduan-grid {{ grid-template-columns:1fr; }}
  .ringkas-item {{ border-right:0; border-bottom:1px solid var(--garis); padding-bottom:12px; }}
  .ringkas-item:last-child {{ border-bottom:0; padding-bottom:0; }}
}}
/* Kartu isian */
[class*="st-key-kartu_"] {{ background:var(--kartu); border:1.5px solid rgba(3,23,47,0.20); border-radius:14px; box-shadow:var(--bayangan); padding:24px; gap:16px;
  transition:box-shadow .2s ease, border-color .2s ease; }}
[class*="st-key-isian_"] {{ gap:8px; }}
.sub-judul {{ font-weight:600; font-size:15px; margin:8px 0 4px; opacity:.8; }}
.lbl {{ font-weight:600; font-size:16px; line-height:1.4; margin-bottom:0.6rem; min-height:1.5em; }}
.lbl .sat {{ font-weight:400; font-size:14px; opacity:.75; }}
.bantuan {{ font-size:13px; line-height:1.45; opacity:.85; margin-bottom:0.75rem; min-height:3em; }}
/* Kolom isian dan dropdown */
[data-testid="stTextInput"] > div > div, [data-testid="stSelectbox"] [role="group"] {{ background:rgba(255,255,255,0.6); border:1.5px solid rgba(3,23,47,0.35);
  border-radius:12px; min-height:52px; transition:border-color .15s ease, box-shadow .15s ease; }}
[data-testid="stTextInput"] > div > div:focus-within, [data-testid="stSelectbox"] [role="group"]:hover, [data-testid="stSelectbox"] [role="group"]:focus-within {{
  border-color:var(--biru) !important; box-shadow:0 0 0 3px rgba(3,23,47,0.10); }}
[data-testid="stSelectbox"] [role="group"][data-expanded="true"] {{ border-color:var(--biru) !important; }}
[data-testid="stTextInput"] input {{ font-weight:600; font-size:20px; text-align:center; color:var(--biru); }}
[data-testid="stTextInput"] input::placeholder {{ color:var(--biru); opacity:.4; font-weight:400; }}
[data-testid="InputInstructions"] {{ display:none; }}
.st-key-cari input {{ font-size:16px; font-weight:400; text-align:left; }}
[data-testid="stSelectbox"] label p {{ font-weight:600; font-size:14px; }}
[data-testid="stSelectbox"] [role="group"] * {{ color:var(--biru); font-weight:600; font-size:16px; cursor:pointer; }}
[data-testid="stSelectbox"] [role="group"] input {{ caret-color:transparent; }}
[data-testid="stSelectbox"] svg {{ fill:var(--biru); }}
div[data-baseweb="popover"] > div {{ background:var(--kartu); border:1px solid var(--garis); border-radius:12px; box-shadow:0 8px 24px rgba(27,51,80,0.18); }}
div[data-baseweb="popover"] ul {{ background:var(--kartu); padding:4px; }}
div[data-baseweb="popover"] li {{ border-radius:8px; color:var(--biru); font-weight:600; font-size:15px; transition:background .12s ease; }}
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] {{ background:rgba(3,23,47,0.09); }}
[data-testid="stForm"] {{ border:0 !important; padding:0 !important; }}
.galat-isi {{ color:{MERAH}; font-weight:600; font-size:13px; line-height:1.4; margin-bottom:.5rem; animation:getar .35s ease; }}
.galat-isi {{ color:{MERAH} !important; }}
[class*="st-key-isian_"][class*="_salah"] [data-testid="stTextInput"] > div > div {{ border-color:{MERAH} !important; background:rgba(240,58,42,0.07); box-shadow:0 0 0 3px rgba(240,58,42,0.14); }}
@keyframes getar {{ 20% {{ transform:translateX(-4px); }} 60% {{ transform:translateX(4px); }} }}
.bantuan {{ min-height:4.3em; }}
/* Sembunyikan badge dan foto profil bawaan Streamlit Cloud (menutupi menu bawah di HP) */
[class*="viewerBadge"], [class*="_profileContainer"], [class*="_profilePreview"], [data-testid="appCreatorAvatar"],
[data-testid="manage-app-button"], .stDeployButton, [data-testid="stStatusWidget"] {{ display:none !important; visibility:hidden !important; }}
[data-testid="stAlert"] {{ background:var(--kartu); border:1px solid var(--garis); border-left:4px solid var(--merah); border-radius:12px; }}
[data-testid="stAlert"] * {{ color:var(--biru); }}
/* Pilihan Turun / Tetap / Naik */
[class*="st-key-sim_"] {{ width:100% !important; }}
[class*="st-key-sim_"] [data-testid="stRadio"] {{ width:100%; }}
[class*="st-key-sim_"] [role="radiogroup"] {{ display:flex; gap:4px; padding:4px; border-radius:12px; width:100%; box-sizing:border-box;
  background:rgba(255,255,255,0.55); border:1.5px solid rgba(3,23,47,0.25); }}
[class*="st-key-sim_"] [role="radiogroup"] > div {{ flex:1; }}
[class*="st-key-sim_"] [data-testid="stRadioOption"] {{ display:flex; justify-content:center; width:100%; padding:10px 0; border-radius:9px; margin:0; cursor:pointer;
  box-sizing:border-box; transition:background .15s ease; }}
[class*="st-key-sim_"] [data-testid="stRadioOption"] > div {{ display:flex; justify-content:center; }}
[class*="st-key-sim_"] [data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
[class*="st-key-sim_"] [data-testid="stRadioOption"] p {{ font-weight:600; font-size:15px; text-align:center; margin:0; white-space:nowrap; }}
[class*="st-key-sim_"] [data-testid="stRadioOption"]:hover {{ background:rgba(3,23,47,0.07); }}
[class*="st-key-sim_"] [data-testid="stRadioOption"][data-selected="true"] {{ background:var(--biru); }}
[class*="st-key-sim_"] [data-testid="stRadioOption"][data-selected="true"] p {{ color:var(--latar); }}
/* Tombol */
[data-testid="stElementContainer"]:has(.stButton), [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
[data-testid="stButton"], [data-testid="stFormSubmitButton"], .stButton, .st-key-lain, .st-key-ubah, .st-key-rata2, .st-key-cek {{ width:100% !important; }}
.stButton > button, [data-testid="stFormSubmitButton"] > button {{ background:var(--kartu); color:var(--biru); border:1.5px solid rgba(3,23,47,0.35); border-radius:14px;
  min-height:52px; padding:12px 20px; width:100%; transition:transform .15s ease, box-shadow .15s ease, translate .25s cubic-bezier(.2,.8,.2,1); translate:var(--mx,0px) var(--my,0px); }}
.stButton > button p, [data-testid="stFormSubmitButton"] > button p {{ font-size:16px; font-weight:600; margin:0; text-align:center; }}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{ transform:translateY(-1px); box-shadow:0 4px 12px rgba(27,51,80,0.18); border-color:var(--biru); color:var(--biru); }}
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active {{ transform:scale(.98); }}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
  position:relative; overflow:hidden; background:var(--biru); color:var(--latar); border:0; border-bottom:4px solid var(--merah); min-height:52px; }}
.stButton > button[kind="primary"]::after, [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]::after {{
  content:""; position:absolute; top:0; left:-75%; width:50%; height:100%;
  background:linear-gradient(120deg, transparent, rgba(255,255,255,0.22), transparent); transform:skewX(-20deg); transition:left .55s ease; pointer-events:none; }}
.stButton > button[kind="primary"]:hover::after, [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover::after {{ left:135%; }}
.stButton > button[kind="primary"] p, [data-testid="stFormSubmitButton"] > button p {{ color:inherit; }}
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] p, .stButton > button[kind="primary"] p {{ color:var(--latar); }}
/* Panel hasil */
.panel {{ position:relative; overflow:hidden; background:var(--kartu); border:1.5px solid rgba(3,23,47,0.20); border-radius:14px; box-shadow:var(--bayangan); padding:24px; display:flex; flex-direction:column; gap:20px; align-items:center; width:100%; box-sizing:border-box; margin-top:0; }}
.panel h2 {{ align-self:flex-start; font-size:20px; margin:0; padding:0; }}
.panel-atas {{ display:flex; align-items:center; justify-content:space-between; width:100%; gap:12px; }}
.status-siap {{ font-size:12px; font-weight:600; padding:4px 10px; border-radius:99px; background:rgba(3,23,47,0.08); color:var(--biru); }}
.gauge {{ position:relative; width:208px; height:208px; }}
.gauge .angka {{ position:absolute; left:0; right:0; top:72px; text-align:center; font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:56px; line-height:1.15; color:var(--merah); }}
.gauge.kosong svg {{ animation:putarPelan 28s linear infinite; }}
.gauge.kosong .angka {{ font-size:22px; top:82px; color:var(--biru); opacity:.8; line-height:1.3; animation:denyutTeks 2.6s ease-in-out infinite; }}
.gauge.kosong .angka small {{ display:block; font-family:'Inter',system-ui,sans-serif; font-size:12px; font-weight:600; opacity:.7; margin-top:2px; }}
.langkah {{ display:flex; flex-direction:column; gap:12px; width:100%; font-size:15px; line-height:1.5; }}
.langkah div {{ display:flex; gap:12px; align-items:flex-start; padding:10px 12px; border-radius:10px; background:rgba(255,255,255,0.45); border:1px solid var(--garis);
  transition:transform .2s ease, background .2s ease, border-color .2s ease; animation:naik .45s cubic-bezier(.2,.8,.2,1) both; }}
.langkah div:nth-child(2) {{ animation-delay:.08s; }}
.langkah div:nth-child(3) {{ animation-delay:.16s; }}
.langkah div:hover {{ transform:translateX(4px); background:rgba(255,255,255,0.75); border-color:rgba(3,23,47,0.28); }}
.langkah b {{ font-weight:600; color:var(--merah); }}
.hasil-biru {{ position:relative; overflow:hidden; background:var(--biru); border:1.5px solid rgba(3,23,47,0.28); border-radius:14px; padding:24px; display:flex; flex-direction:column; gap:16px; margin:0 0 1rem; width:100%; box-sizing:border-box; }}
.hasil-biru > p {{ color:var(--latar); text-align:center; font-size:16px; margin:0; }}
.hasil-biru .gaugekartu {{ background:var(--kartu); border:1px solid var(--garis); border-radius:14px; padding:24px 16px; display:flex; justify-content:center; box-shadow:var(--bayangan); }}
.hasil-biru .verdict {{ font-family:'Fraunces',Georgia,serif; font-weight:600; color:var(--latar) !important; font-size:30px; line-height:1.2; text-align:center; margin:0; padding:0;
  animation:popMasuk .55s cubic-bezier(.2,.8,.2,1) .15s both; }}
.ambang {{ font-size:13px; margin-top:-4px; color:var(--latar); text-align:center; opacity:.88; }}
/* Overlay loading di panel kanan */
.muat-overlay {{ position:absolute; inset:0; z-index:20; background:rgba(250,237,203,0.92); backdrop-filter:blur(4px);
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:14px; padding:24px; text-align:center;
  opacity:0; visibility:hidden; pointer-events:none; transition:opacity .2s ease, visibility 0s linear .2s; }}
.hasil-biru .muat-overlay {{ background:rgba(3,23,47,0.90); }}
.hasil-biru .muat-overlay * {{ color:var(--latar) !important; }}
.stApp[data-test-script-state="running"] .muat-overlay, .sedang-proses .muat-overlay {{
  opacity:1; visibility:visible; pointer-events:auto; transition-delay:0s; }}
.muat-cincin {{ width:54px; height:54px; border-radius:50%; border:4px solid rgba(3,23,47,0.15); border-top-color:var(--merah); border-right-color:var(--biru);
  animation:putar .85s linear infinite; }}
.hasil-biru .muat-cincin {{ border-color:rgba(244,224,181,0.2); border-top-color:var(--merah); border-right-color:var(--latar); }}
.muat-teks {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:20px; animation:denyutTeks 1.2s ease-in-out infinite; }}
.muat-sub {{ font-size:13px; opacity:.8; }}
.faktor {{ display:flex; flex-direction:column; gap:0; margin-bottom:1rem; padding-top:12px; }}
.faktor details.kartu {{ background:transparent; border:0; border-top:1px solid var(--garis); border-radius:0; box-shadow:none; padding:14px 0; animation:none; }}
.faktor details.kartu:first-child {{ border-top:0; padding-top:0; }}
.faktor details.kartu:hover {{ transform:none; border-color:var(--garis); }}
details.kartu {{ background:var(--kartu); border:1px solid var(--garis); border-radius:14px; padding:16px; box-shadow:var(--bayangan); }}
details.kartu summary {{ list-style:none; cursor:pointer; display:flex; align-items:center; gap:12px; font-weight:600; font-size:16px; line-height:1.5; }}
details.kartu summary::-webkit-details-marker {{ display:none; }}
details.kartu summary .sisi {{ margin-left:auto; font-size:14px; font-weight:600; white-space:nowrap; }}
details.kartu .sub {{ font-size:14px; line-height:1.4; margin-top:8px; }}
details.zat summary::after {{ content:"›"; margin-left:auto; font-size:24px; line-height:1; opacity:.6; }}
.faktor details.kartu summary::after {{ content:"›"; margin-left:8px; font-size:24px; line-height:1; opacity:.6; }}
details.zat .isi {{ margin-top:12px; font-size:14px; line-height:1.5; display:flex; flex-direction:column; gap:6px; }}
.grafik {{ display:flex; flex-direction:column; gap:16px; margin-bottom:1rem; padding-top:12px; }}
.grafik .baris {{ display:flex; flex-direction:column; gap:6px; }}
.grafik .nm {{ font-weight:600; font-size:16px; line-height:1.5; }}
.grafik .bar {{ display:flex; align-items:center; gap:8px; font-size:14px; white-space:nowrap; }}
.grafik .bar i {{ flex:none; }}
.grafik .bar i {{ display:block; height:12px; border-radius:4px; background:var(--biru); }}
.grafik .bar i.rata {{ background:var(--kartu); border:1.5px solid var(--biru); box-sizing:border-box; }}
.simulator {{ background:var(--kartu); border:1px solid var(--garis); border-radius:14px; padding:20px; box-shadow:var(--bayangan); margin-bottom:16px; }}
.simulator .besar {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:56px; line-height:1.15; color:var(--merah); }}
.meter {{ height:10px; border:1px solid var(--garis); border-radius:4px; overflow:hidden; margin:8px 0 16px; }}
.meter i {{ display:block; height:10px; background:var(--biru); border-radius:4px; }}
.catatan {{ font-size:14px; line-height:1.4; }}
.angka-besar {{ display:flex; gap:48px; margin-bottom:32px; flex-wrap:wrap; }}
.angka-besar > div {{ flex:1; min-width:180px; display:flex; flex-direction:column; gap:4px; }}
.angka-besar .n {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:56px; line-height:1.15; }}
.blok-teks {{ margin-bottom:32px; max-width:880px; }}
.blok-teks h2 {{ font-size:20px; margin:0 0 8px; padding:0; }}
.blok-teks p {{ font-size:16px; line-height:1.5; margin:0; }}
[data-testid="stSlider"] [role="slider"] {{ background:var(--biru); }}
/* Animasi (hanya opacity dan transform agar ringan) */
@keyframes naik {{ from {{ opacity:0; transform:translateY(14px); }} }}
@keyframes popMasuk {{ from {{ opacity:0; transform:scale(.94) translateY(8px); }} to {{ opacity:1; transform:scale(1) translateY(0); }} }}
@keyframes denyutCincin {{ 0%, 100% {{ transform:scale(1); opacity:.85; }} 50% {{ transform:scale(1.03); opacity:1; }} }}
@keyframes denyutTeks {{ 0%, 100% {{ opacity:.7; }} 50% {{ opacity:1; }} }}
@keyframes putarPelan {{ from {{ transform:rotate(0deg); }} to {{ transform:rotate(360deg); }} }}
@keyframes kedipMerah {{ 0%, 100% {{ transform:scale(1); opacity:1; }} 50% {{ transform:scale(1.22); opacity:.75; }} }}
@keyframes gradasiHero {{ 0%, 100% {{ background-position:0% 50%; }} 50% {{ background-position:100% 50%; }} }}
@keyframes apung {{ 0%, 100% {{ transform:translate(0, 0) scale(1); }} 50% {{ transform:translate(-18px, 14px) scale(1.08); }} }}
@keyframes isi {{ from {{ stroke-dashoffset:var(--k); }} }}
@keyframes riak {{ from {{ transform:translate(-50%,-50%) scale(0); opacity:.55; }} to {{ transform:translate(-50%,-50%) scale(2.8); opacity:0; }} }}
.efek-riak {{ position:fixed; width:44px; height:44px; border-radius:50%; background:radial-gradient(circle, rgba(240,58,42,0.45), rgba(3,23,47,0.15));
  pointer-events:none; z-index:9997; animation:riak .55s cubic-bezier(.2,.8,.2,1) forwards; }}
@keyframes tumbuh {{ from {{ transform:scaleX(0); }} }}
@property --n {{ syntax:'<integer>'; inherits:false; initial-value:0; }}
@keyframes hitung {{ from {{ --n:0; }} }}
.hero, .hasil-biru {{ animation:naik .5s cubic-bezier(.2,.8,.2,1) both; }}
.faktor details:nth-child(2) {{ animation-delay:.08s; }} .faktor details:nth-child(3) {{ animation-delay:.16s; }}
details.kartu {{ transition:transform .15s ease, border-color .15s ease; }}
details.kartu:hover {{ transform:translateY(-2px); border-color:rgba(3,23,47,0.35); }}
details.kartu[open] .sub, details.zat[open] .isi {{ animation:naik .25s ease both; }}
.gauge .angka.hitung {{ counter-reset:num var(--n); animation:hitung 1s cubic-bezier(.2,.8,.2,1) both; }}
.gauge .angka.hitung::after {{ content:counter(num) "%"; }}
.meter i {{ transition:width .3s ease; }}
.hasil-anchor {{ scroll-margin-top:84px; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation:none !important; transition:none !important; scroll-behavior:auto !important; }} }}
/* Pemuatan: bilah atas, spinner tombol, layar awal */
.bilah-muat {{ position:fixed; top:0; left:0; right:0; height:3px; z-index:9999; overflow:hidden; opacity:0; pointer-events:none; transition:opacity .3s ease .4s; }}
.bilah-muat::before {{ content:""; position:absolute; top:0; bottom:0; left:0; width:40%; background:var(--merah); animation:geser 1s ease-in-out infinite; }}
.stApp[data-test-script-state="running"] .bilah-muat {{ opacity:1; transition-delay:0s; }}
@keyframes geser {{ from {{ transform:translateX(-100%); }} to {{ transform:translateX(250%); }} }}
@keyframes putar {{ to {{ transform:rotate(360deg); }} }}
.stApp[data-test-script-state="running"] [data-testid="stFormSubmitButton"] > button p::after {{ content:""; display:inline-block; width:14px; height:14px; margin-left:10px;
  border:2px solid currentColor; border-right-color:transparent; border-radius:50%; vertical-align:-2px; animation:putar .7s linear infinite; }}
.splash {{ position:fixed; inset:0; z-index:10000; background:var(--latar); display:flex; flex-direction:column; align-items:center; justify-content:center; gap:20px;
  pointer-events:none; animation:splash-hilang .4s ease .8s forwards; }}
.splash .logo {{ margin:0; }}
.splash .logo .mono {{ animation:denyut 1s ease-in-out infinite; }}
.splash .garis-muat {{ position:relative; width:120px; height:3px; border-radius:2px; background:var(--garis); overflow:hidden; }}
.splash .garis-muat::before {{ content:""; position:absolute; top:0; bottom:0; left:0; width:40%; background:var(--merah); animation:geser 1s ease-in-out infinite; }}
@keyframes denyut {{ 50% {{ transform:scale(1.12); }} }}
@keyframes splash-hilang {{ to {{ opacity:0; visibility:hidden; }} }}
.st-key-sistem {{ position:absolute; width:0; height:0; margin:0; padding:0; overflow:hidden; pointer-events:none; }}
/* Scroll reveal & animasi kartu (jalan di CSS murni maupun JS) */
[class*="st-key-kartu_"], .panel, .ringkas-strip {{ animation:naik .5s cubic-bezier(.2,.8,.2,1) both; }}
.grafik .bar i {{ transform-origin:left; animation:tumbuh .85s cubic-bezier(.2,.8,.2,1) .15s both; }}
html.rv-siap [data-rv="0"] {{ opacity:0; translate:0 18px; }}
html.rv-siap [data-rv="1"] {{ opacity:1; translate:0 0;
  transition:opacity .55s cubic-bezier(.2,.8,.2,1) var(--rv-d,0s), translate .55s cubic-bezier(.2,.8,.2,1) var(--rv-d,0s), transform .15s ease, border-color .15s ease; }}
html.rv-siap .grafik .baris[data-rv="0"] .bar i {{ transform:scaleX(0); animation:none; }}
html.rv-siap .grafik .baris[data-rv="1"] .bar i {{ transform:scaleX(1); transition:transform .9s cubic-bezier(.2,.8,.2,1) .2s; }}
/* Header lengket */
div:has(> .st-key-topbar), div:has(> .st-key-sistem) {{ display:contents; }}
.st-key-topbar {{ position:sticky; top:0; z-index:60; width:calc(100% + 2 * var(--px)) !important; max-width:none !important; box-sizing:border-box; margin:calc(-1 * var(--pt) - 16px) calc(-1 * var(--px)) 16px;
  padding:14px var(--px); background:var(--latar); border-bottom:1px solid var(--garis); transition:box-shadow .2s ease; }}
.st-key-topbar[data-gulir="1"] {{ box-shadow:0 4px 12px rgba(27,51,80,0.12); }}
.tb {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:0; }}
.tb-kiri {{ display:flex; align-items:center; gap:12px; min-width:0; }}
.tb-merk {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:22px; line-height:1.2; }}
.tb-pisah {{ width:1px; height:18px; background:rgba(3,23,47,0.25); }}
.tb-judul {{ font-weight:600; font-size:15px; }}
.pil {{ background:var(--biru); border-radius:99px; border-bottom:3px solid var(--merah); padding:6px 14px; font-weight:600; font-size:14px; white-space:nowrap; }}
.pil, .pil * {{ color:var(--latar) !important; }}
/* Bottom sheet */
.bs-latar {{ position:fixed; inset:0; z-index:10001; background:rgba(3,23,47,0.45); opacity:0; visibility:hidden; transition:opacity .25s ease, visibility 0s linear .3s; }}
.bs-latar.buka {{ opacity:1; visibility:visible; transition-delay:0s; }}
.bs-lembar {{ position:absolute; left:50%; bottom:0; width:min(560px,100%); max-height:80vh; overflow:auto; box-sizing:border-box; background:var(--kartu); color:var(--biru);
  border-radius:20px 20px 0 0; padding:12px 24px calc(24px + env(safe-area-inset-bottom)); transform:translate(-50%,100%);
  transition:transform .3s cubic-bezier(.2,.8,.2,1); box-shadow:0 -8px 32px rgba(3,23,47,0.25); font-family:'Inter',system-ui,sans-serif; }}
.bs-latar.buka .bs-lembar {{ transform:translate(-50%,0); }}
.bs-pegangan {{ width:44px; height:5px; border-radius:3px; background:rgba(3,23,47,0.25); margin:0 auto 16px; touch-action:none; }}
.bs-lencana {{ background:var(--biru); color:var(--latar); border-radius:99px; padding:3px 12px; font-size:13px; font-weight:600; margin-bottom:8px; }}
.bs-judul {{ font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:22px; line-height:1.25; margin:0 0 8px; color:var(--biru); }}
.bs-isi {{ font-size:15px; line-height:1.55; color:var(--biru); }}
.bs-isi div {{ margin-bottom:8px; }}
.bs-tutup {{ margin-top:16px; width:100%; min-height:52px; border-radius:14px; border:0; border-bottom:4px solid var(--merah); background:var(--biru); color:var(--latar);
  font-weight:600; font-size:16px; font-family:inherit; cursor:pointer; }}
/* Tarik untuk muat ulang */
.ptr {{ position:fixed; top:0; left:50%; margin-left:-22px; z-index:9998; width:44px; height:44px; border-radius:50%; background:var(--kartu); border:1px solid var(--garis);
  box-shadow:0 4px 12px rgba(27,51,80,0.18); display:flex; align-items:center; justify-content:center; opacity:0; transform:translateY(-60px);
  transition:transform .25s ease, opacity .25s ease; pointer-events:none; }}
.ptr.tarik {{ transition:none; }}
.ptr svg {{ transition:transform .15s ease; }}
.ptr.muat svg {{ display:none; }}
.ptr.muat::after {{ content:""; width:20px; height:20px; border:3px solid var(--biru); border-right-color:transparent; border-radius:50%; animation:putar .7s linear infinite; }}
/* Navigasi bawah (HP) */
.st-key-halaman_bawah {{ display:none; }}
.st-key-halaman_bawah [data-testid="stRadio"] {{ width:100%; }}
.st-key-halaman_bawah [role="radiogroup"] {{ display:flex; gap:4px; width:100%; }}
.st-key-halaman_bawah [role="radiogroup"] > div {{ flex:1; }}
.st-key-halaman_bawah [data-testid="stRadioOption"] {{ display:flex; flex-direction:column; align-items:center; gap:2px; width:100%; padding:8px 0; border-radius:12px; margin:0;
  cursor:pointer; box-sizing:border-box; transition:background .2s ease; }}
.st-key-halaman_bawah [data-testid="stRadioOption"] > div {{ display:flex; justify-content:center; }}
.st-key-halaman_bawah [data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
.st-key-halaman_bawah [data-testid="stRadioOption"]::before {{ content:""; width:22px; height:22px; background-repeat:no-repeat; background-position:center; }}
.st-key-halaman_bawah [data-testid="stRadioOption"] p {{ font-size:12px; font-weight:600; margin:0; line-height:1.3; }}
.st-key-halaman_bawah [data-testid="stRadioOption"][data-selected="true"] {{ background:var(--biru); }}
.st-key-halaman_bawah [data-testid="stRadioOption"][data-selected="true"] p {{ color:var(--latar); }}
@media (max-width: 800px) {{
  .st-key-halaman_bawah {{ display:block; position:fixed; left:0; right:0; bottom:0; width:100% !important; max-width:none !important; box-sizing:border-box; z-index:100; background:var(--kartu); border-top:1px solid var(--garis);
    padding:6px 8px calc(6px + env(safe-area-inset-bottom)); box-shadow:0 -4px 12px rgba(27,51,80,0.10); }}
}}
/* Scroll snap (HP dan layar sentuh) */
@media (max-width: 800px), (pointer: coarse) {{
  [data-testid="stMain"] {{ scroll-snap-type:y proximity; scroll-padding-top:76px; overscroll-behavior-y:contain; }}
  [class*="st-key-kartu_"], .hasil-biru, .panel {{ scroll-snap-align:start; }}
}}
@media (max-width: 800px) {{
  .block-container {{ --pt:24px; --px:20px; padding-bottom:110px !important; }}
  [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"], [data-testid="stHeader"] {{ display:none !important; }}
  .hero {{ padding:24px; }} .hero h1, .judul-layar {{ font-size:30px; }}
  .angka-besar {{ gap:24px; }}
}}
"""

for _i, _p in enumerate(NAV_IKON, start=1):
    CSS += f"""
.st-key-halaman_bawah [role="radiogroup"] > div:nth-of-type({_i}) [data-testid="stRadioOption"]::before {{ background-image:{_svg(_p, BIRU)}; }}
.st-key-halaman_bawah [role="radiogroup"] > div:nth-of-type({_i}) [data-testid="stRadioOption"][data-selected="true"]::before {{ background-image:{_svg(_p, LATAR)}; }}
"""

def html(s: str):
    """Tampilkan HTML tanpa risiko diparsing sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)

def fid(x, desimal=2):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{desimal}f}".replace(".", ",")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _latih_model_fallback(folder: Path) -> dict:
    """Latih ulang pipeline yang sama persis bila file .joblib gagal dibuka (beda versi Python/library)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df_red = pd.read_csv(folder / "winequality-red.csv", sep=";")
    df_white = pd.read_csv(folder / "winequality-white.csv", sep=";")
    df_red["jenis_wine"] = "red"
    df_white["jenis_wine"] = "white"
    df = pd.concat([df_red, df_white], ignore_index=True).drop_duplicates().reset_index(drop=True)
    df["target_baik"] = (df["quality"] >= 7).astype(int)
    df["rasio_so2_bebas"] = df["free sulfur dioxide"] / df["total sulfur dioxide"]
    X = df.drop(columns=["quality", "target_baik"])
    y = df["target_baik"]

    strat_key = y.astype(str) + "_" + X["jenis_wine"]
    X_temp, _, y_temp, _ = train_test_split(X, y, test_size=0.20, stratify=strat_key, random_state=42)
    strat_temp = y_temp.astype(str) + "_" + X_temp["jenis_wine"]
    X_train, _, y_train, _ = train_test_split(X_temp, y_temp, test_size=0.25, stratify=strat_temp, random_state=42)

    kol_num = [c for c in X.columns if c != "jenis_wine"]
    pre = ColumnTransformer([("num", StandardScaler(), kol_num), ("cat", OneHotEncoder(drop="if_binary"), ["jenis_wine"])])
    pipe = Pipeline([
        ("pre", pre),
        ("model", RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=4,
            max_features=0.5, class_weight="balanced", random_state=42, n_jobs=1,
        )),
    ])
    pipe.fit(X_train, y_train)
    return {"pipeline": pipe, "ambang": 0.56, "fitur": X.columns.tolist()}

@st.cache_resource(show_spinner=False)
def muat_model():
    folder = Path(__file__).parent
    try:
        paket = joblib.load(folder / "model_kualitas_wine.joblib")
        paket["pipeline"].named_steps["model"].n_jobs = 1   # untuk data sedikit, 1 proses lebih cepat
        return paket
    except Exception:
        return _latih_model_fallback(folder)

def _frame(daftar, jenis):
    paket = muat_model()
    d = pd.DataFrame([{**n, "jenis_wine": jenis} for n in daftar])
    # SAMA dengan tambah_fitur() di notebook
    d["rasio_so2_bebas"] = d["free sulfur dioxide"] / d["total sulfur dioxide"]
    return d[paket["fitur"]]

def peluang_banyak(daftar, jenis):
    """Probabilitas 'baik' untuk banyak wine sekaligus (satu kali panggil model)."""
    return muat_model()["pipeline"].predict_proba(_frame(daftar, jenis))[:, 1]

def peluang(nilai: dict, jenis: str) -> float:
    return float(peluang_banyak([nilai], jenis)[0])

def lengkapi(diisi: dict, jenis: str, dasar: dict | None = None) -> dict:
    """Angka yang tidak diisi (mode Cepat) diambil dari contoh terpilih atau rata-rata dataset."""
    rata = dasar or STATS["mean"][jenis]
    return {k: (diisi[k] if diisi.get(k) is not None else rata[k]) for k in FITUR}

def kata_level(x, rata, sd):
    z = (x - rata) / sd if sd else 0
    if abs(z) < 0.5:
        return "agak tinggi" if z >= 0 else "agak rendah"
    if abs(z) < 1:
        return "cukup tinggi" if z > 0 else "cukup rendah"
    return "tinggi" if z > 0 else "rendah"

def faktor_utama(nilai: dict, jenis: str, p: float):
    """3 zat yang paling menggeser peluang, dibanding jika zat itu bernilai rata-rata."""
    rata = STATS["mean"][jenis]
    ps = peluang_banyak([{**nilai, k: rata[k]} for k in FITUR], jenis)
    urut = sorted(zip(FITUR, p - ps), key=lambda t: abs(t[1]), reverse=True)
    return [(k, float(d)) for k, d in urut[:3]]

def parse_angka(teks: str) -> float:
    """Terima 11,8 maupun 11.8 (juga 1.234,5)."""
    s = teks.strip().replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(".", "")
    return float(s.replace(",", "."))

def teks_angka(k, v):
    return (FITUR[k][3] % v).replace(".", ",")

def rentang(k):
    return float(STATS["min"][k]), float(STATS["max"][k])

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
S = st.session_state
S.setdefault("simpan", {})          # isian disimpan agar tidak hilang saat pindah halaman
S.setdefault("hasil", None)
S.setdefault("galat", {})
S.setdefault("mode", "Cepat")
S.setdefault("jenis", "Merah")
S.setdefault("contoh_pilih", "Isi sendiri")
S.setdefault("contoh_nilai", None)
S.setdefault("contoh_jenis", None)

SIM_RANGE = {"alcohol": (7.0, 16.0), "density": (0.9870, 1.0010), "volatile acidity": (0.08, 1.20)}
# Besar perubahan untuk pilihan Turun / Naik pada percobaan "Coba ubah angkanya"
SIM_LANGKAH = {"alcohol": 1.0, "density": 0.002, "volatile acidity": 0.15}

def hapus_isian():
    S["galat"] = {}
    for k in FITUR:
        S[f"in_{k}"] = ""
    S["simpan"] = {}
    S["contoh_nilai"] = None
    S["contoh_jenis"] = None

def pilih_contoh():
    S["galat"] = {}
    nama = S["contoh_pilih"]
    S["hasil"] = None
    if nama not in CONTOH:
        hapus_isian()
        return
    jenis, _, nilai = CONTOH[nama]
    S["jenis"] = jenis
    S["contoh_nilai"] = {k: float(v) for k, v in nilai.items()}
    S["contoh_jenis"] = JENIS[jenis]
    S["simpan"] = {k: teks_angka(k, v) for k, v in nilai.items()}
    for k, teks in S["simpan"].items():
        S[f"in_{k}"] = teks

def isi_rata():
    S["galat"] = {}
    """Isi semua kolom dengan rata-rata wine sejenis; pengguna tinggal mengubah angka yang ia ketahui."""
    jenis = JENIS[S["jenis"]]
    S["simpan"] = {k: teks_angka(k, STATS["mean"][jenis][k]) for k in FITUR}
    for k, teks in S["simpan"].items():
        S[f"in_{k}"] = teks
    S["contoh_nilai"] = None
    S["contoh_jenis"] = None
    S["contoh_pilih"] = "Isi sendiri"
    S["hasil"] = None

def dasar_contoh():
    if S.get("contoh_nilai") and S.get("contoh_jenis") == JENIS[S["jenis"]]:
        return S["contoh_nilai"]
    return None

def reset_semua():
    hapus_isian()
    S["contoh_pilih"] = "Isi sendiri"
    S["hasil"] = None

def ubah_data():
    S["galat"] = {}
    S["hasil"] = None

def kembalikan_sim():
    h = S["hasil"]
    for k in SIM_LANGKAH:
        S[f"sim_{k}"] = "Tetap"

def ke_halaman(nama: str):
    S["halaman"] = nama
    S["halaman_bawah"] = nama

def gunakan_contoh_beranda(nama: str):
    S["contoh_pilih"] = nama
    pilih_contoh()
    ke_halaman("Prediksi")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    html("<div class='logo'><div class='mono'><i class='a'></i><i class='b'></i><i class='c'></i></div><b>Terroir</b></div>")
    halaman = st.radio("Navigasi", HALAMAN, key="halaman", label_visibility="collapsed")

IKON_LABU = "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#03172f' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M10 2v7.5L4.5 19a2 2 0 0 0 1.7 3h11.6a2 2 0 0 0 1.7-3L14 9.5V2'/><path d='M8.5 2h7'/></svg>"
IKON_TETES = "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#03172f' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 2.7C8 7 5.5 10 5.5 13.5a6.5 6.5 0 0 0 13 0C18.5 10 16 7 12 2.7z'/></svg>"
IKON_CEK = "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#03172f' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='10'/><path d='m9 12 2 2 4-4'/></svg>"

def gauge(persen: int | None):
    k = 2 * np.pi * 90
    dasar = "<circle cx='104' cy='104' r='90' fill='none' stroke='rgba(3,23,47,0.12)' stroke-width='14'/>"
    if persen is None:
        putus = ("<circle cx='104' cy='104' r='90' fill='none' stroke='rgba(3,23,47,0.22)' stroke-width='6' "
                 "stroke-dasharray='10 10' stroke-linecap='round'/>")
        return f"<div class='gauge kosong'><svg width='208' height='208' viewBox='0 0 208 208'>{dasar}{putus}</svg><div class='angka'>Siap<small>Belum dihitung</small></div></div>"
    off = k * (1 - persen / 100)
    return (f"<div class='gauge'><svg width='208' height='208' viewBox='0 0 208 208'>{dasar}"
            f"<circle cx='104' cy='104' r='90' fill='none' stroke='{BIRU}' stroke-width='14' stroke-linecap='round' "
            f"stroke-dasharray='{k:.1f}' style='--k:{k:.1f};stroke-dashoffset:{off:.1f};animation:isi 1s cubic-bezier(.2,.8,.2,1) both' "
            f"transform='rotate(-90 104 104)'/></svg><div class='angka hitung' style='--n:{persen}'></div></div>")

MUAT_OVERLAY = ("<div class='muat-overlay'><div class='muat-cincin'></div>"
                "<div class='muat-teks'>Memproses prediksi...</div>"
                "<div class='muat-sub'>Menghitung peluang &amp; faktor utama</div></div>")

# ---------------------------------------------------------------------------
# Halaman: Beranda
# ---------------------------------------------------------------------------
def halaman_beranda():
    html(f"<div class='hero'><div class='kecil'>Terroir, penyaring awal kualitas wine Vinho Verde</div>"
         f"<h1>Cek potensi kualitas wine dari hasil uji lab</h1>"
         f"<p>Masukkan 4 atau 11 parameter laboratorium wine Anda untuk memprediksi peluang wine bernilai baik dengan model Random Forest.</p>"
         f"<div class='chips'><div class='chip'>{IKON_LABU}<span>6.497 data wine</span></div>"
         f"<div class='chip'>{IKON_TETES}<span>11 uji lab</span></div>"
         f"<div class='chip'>{IKON_CEK}<span>Merah dan putih</span></div></div></div>")

    cta1, cta2 = st.columns(2, gap="medium")
    with cta1:
        st.button("Mulai Prediksi  →", type="primary", key="beranda_mulai", on_click=ke_halaman, args=("Prediksi",), use_container_width=True)
    with cta2:
        st.button("Lihat Panduan Data", key="beranda_panduan", on_click=ke_halaman, args=("Panduan Data",), use_container_width=True)

    html("<h2 class='bagian fraunces' style='margin-top:28px'>Cara kerja singkat</h2>"
         "<div class='beranda-grid'>"
         "<div class='kartu-info'><div class='nomor-langkah'>1</div><h3>Isi data lab</h3>"
         "<p>Pilih mode Cepat (4 angka utama) atau Lengkap (11 angka lab), atau mulai dari contoh wine.</p></div>"
         "<div class='kartu-info'><div class='nomor-langkah'>2</div><h3>Analisis model</h3>"
         "<p>Algoritma Random Forest membandingkan profil kimia wine Anda dengan pola 6.497 data Vinho Verde.</p></div>"
         "<div class='kartu-info'><div class='nomor-langkah'>3</div><h3>Lihat &amp; simulasi</h3>"
         "<p>Dapatkan persentase peluang, 3 faktor paling berpengaruh, serta simulator ubah angka.</p></div>"
         "</div>")

    html("<h2 class='bagian fraunces'>Coba cepat dengan contoh wine</h2>")
    c_kiri, c_kanan = st.columns(2, gap="medium")
    for idx, (nama, (jenis, ringkas, _)) in enumerate(CONTOH.items()):
        lencana = "lencana-merah" if jenis == "Merah" else "lencana-putih"
        kol = c_kiri if idx % 2 == 0 else c_kanan
        with kol:
            html(f"<div class='contoh-kartu'><span class='lencana-jenis {lencana}'>Wine {jenis}</span>"
                 f"<div><h3>{nama}</h3><p>{ringkas}</p></div></div>")
            st.button(f"Gunakan contoh ini  →", key=f"beranda_contoh_{idx}", on_click=gunakan_contoh_beranda, args=(nama,), use_container_width=True)

    html("<div class='ringkas-strip'>"
         "<div class='ringkas-item'><div class='n'>6.497</div><div class='k'>Data wine Vinho Verde (Cortez et al., 2009)</div></div>"
         "<div class='ringkas-item'><div class='n'>56%</div><div class='k'>Ambang batas peluang wine dinilai baik</div></div>"
         "<div class='ringkas-item'><div class='n'>Random Forest</div><div class='k'>Alat bantu penyaring awal, penilaian akhir oleh ahli</div></div>"
         "</div>")

# ---------------------------------------------------------------------------
# Halaman: Prediksi
# ---------------------------------------------------------------------------
MODE_TEKS = {"Cepat": "Cepat: 4 angka utama", "Lengkap": "Lengkap: 11 angka lab"}

def input_angka(k):
    nama, satuan, _, fmt, bantuan = FITUR[k]
    kunci = f"in_{k}"
    if kunci not in S and k in S["simpan"]:
        S[kunci] = S["simpan"][k]
    dec = int(fmt[2])
    pesan = S.get("galat", {}).get(k)
    lo, hi = rentang(k)
    with st.container(key=f"isian_{k.replace(' ', '_')}" + ("_salah" if pesan else "")):
        html(f"<div class='lbl'>{nama} <span class='sat'>({satuan})</span></div>")
        st.text_input(nama, key=kunci, label_visibility="collapsed",
                      placeholder=f"contoh {teks_angka(k, STATS['mean']['red'][k])}")
        if pesan:
            html(f"<div class='galat-isi' role='alert'>{pesan}</div>")
        html(f"<div class='bantuan'>{bantuan}<br>Umumnya {fid(STATS['p5'][k], dec)} sampai {fid(STATS['p95'][k], dec)}."
             f"<br>Batas isian: {fid(lo, dec)} sampai {fid(hi, dec)}.</div>")

def jalankan_js(js: str):
    """Jalankan JavaScript via iframe same-origin (aman & konsisten di localhost maupun Streamlit Cloud)."""
    import streamlit.components.v1 as components
    components.html(f"<script>{js}</script>", height=0, width=0)

def gulir_ke_hasil():
    """Setelah Cek Kualitas, geser layar halus ke panel hasil."""
    jalankan_js("setTimeout(function(){var d=document;try{if(!d.querySelector('.hasil-anchor')&&window.parent&&window.parent.document){d=window.parent.document;}}catch(err){}"
                "var e=d.querySelector('.hasil-anchor');if(e){e.scrollIntoView({behavior:'smooth',block:'start'});}},250);")

def gulir_atas():
    jalankan_js("setTimeout(function(){var d=document;try{if(!d.querySelector('[data-testid=\"stMain\"]')&&window.parent&&window.parent.document){d=window.parent.document;}}catch(err){}"
                "var m=d.querySelector('[data-testid=\"stMain\"]');if(m){m.scrollTo({top:0,behavior:'smooth'});}},60);")

ANGKA = re.compile(r"^\d+([.,]\d+)?$")

def proses_cek(mode):
    jenis = JENIS[S["jenis"]]
    wajib = CEPAT if mode == "Cepat" else list(FITUR)
    diisi, galat = {}, {}
    for k in wajib:
        nama, satuan, _, fmt, _ = FITUR[k]
        dec = int(fmt[2])
        lo, hi = rentang(k)
        batas = f"antara {fid(lo, dec)} dan {fid(hi, dec)} {satuan}"
        teks = (S.get(f"in_{k}") or "").strip().replace(" ", "")
        if not teks:
            galat[k] = f"Belum diisi. Isi angka {batas}."
            continue
        if not ANGKA.match(teks):
            galat[k] = f"Hanya boleh angka, contoh {teks_angka(k, STATS['mean']['red'][k])}. Huruf dan simbol tidak diterima."
            continue
        v = parse_angka(teks)
        if not lo <= v <= hi:
            galat[k] = f"Di luar batas. Isi angka {batas}."
            continue
        diisi[k] = v
    S["galat"] = galat
    if galat:
        S["hasil"] = None
        st.rerun()
    nilai = lengkapi(diisi, jenis, dasar_contoh())
    p = peluang(nilai, jenis)
    S["hasil"] = {"nilai": nilai, "jenis": jenis, "p": p, "mode": mode, "faktor": faktor_utama(nilai, jenis, p)}
    for k in SIM_LANGKAH:
        S[f"sim_{k}"] = "Tetap"
    S["gulir"] = True
    st.rerun()

def halaman_prediksi():
    h = S["hasil"]
    kecil = "HASIL ANALISIS" if h else "PREDIKSI KUALITAS"
    judul, sub = ("Hasil Prediksi", "Lihat peluang, faktor utama, dan coba ubah angkanya di simulator.") if h else \
                 ("Prediksi Kualitas Wine", "Isi hasil uji lab di sebelah kiri, lalu tekan Cek Kualitas untuk melihat hasilnya di sebelah kanan.")
    html(f"<div class='kepala-layar'><span class='kepala-kecil'>{kecil}</span>"
         f"<h1 class='judul-layar fraunces'>{judul}</h1>"
         f"<p class='sub-layar'>{sub}</p><div class='kepala-garis'></div></div>")

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        with st.container(key="kartu_pilih"):
            html("<h2 class='bagian fraunces'>1. Pilih wine</h2>")
            st.selectbox("Contoh wine (boleh dilewati)", ["Isi sendiri", *CONTOH], key="contoh_pilih", on_change=pilih_contoh,
                         format_func=lambda x: "Isi sendiri (angka kosong)" if x == "Isi sendiri" else f"{x}  ·  {CONTOH[x][1]}")
            a, b = st.columns(2)
            with a:
                st.selectbox("Jenis wine", ["Merah", "Putih"], key="jenis", on_change=ubah_data)
            with b:
                st.selectbox("Berapa angka yang diisi?", ["Cepat", "Lengkap"], key="mode", on_change=ubah_data,
                             format_func=lambda x: MODE_TEKS[x])
            mode = S["mode"]
            if mode == "Cepat":
                sumber = "contoh yang dipilih" if dasar_contoh() else f"rata-rata wine {'merah' if S['jenis'] == 'Merah' else 'putih'}"
                html(f"<p class='catatan'>Cepat: cukup isi 4 angka. 7 angka lainnya diambil dari {sumber}, jadi hasilnya perkiraan kasar. "
                     "Pilih Lengkap bila Anda punya semua hasil lab.</p>")
            else:
                html("<p class='catatan'>Lengkap: isi 11 angka dari hasil uji lab. Hasilnya lebih teliti.</p>")

        with st.container(key="kartu_isi"):
            html("<h2 class='bagian fraunces'>2. Isi angkanya</h2>")
            if S["contoh_pilih"] in CONTOH:
                html("<p class='catatan'>Angka sudah terisi dari contoh. Tinggal tekan Cek Kualitas, ubah angkanya, atau kosongkan isian.</p>")
            else:
                html("<p class='catatan'>Tidak punya semua angkanya? Isi dulu dengan angka rata-rata, lalu ubah angka yang Anda ketahui saja.</p>")
            b_rata, b_kosong = st.columns(2, gap="medium")
            with b_rata:
                st.button("Isi angka rata-rata", key="rata2", on_click=isi_rata, use_container_width=True)
            with b_kosong:
                st.button("Kosongkan isian", key="kosongkan", on_click=reset_semua, use_container_width=True)
            with st.form("form_cek", border=False):
                if mode == "Cepat":
                    c1, c2 = st.columns(2, gap="medium")
                    for i, k in enumerate(CEPAT):
                        with (c1 if i % 2 == 0 else c2):
                            input_angka(k)
                else:
                    for judul_k, daftar in KELOMPOK:
                        html(f"<p class='sub-judul'>{judul_k}</p>")
                        c1, c2 = st.columns(2, gap="medium")
                        for i, k in enumerate(daftar):
                            with (c1 if i % 2 == 0 else c2):
                                input_angka(k)
                kirim = st.form_submit_button("Cek Kualitas  →", type="primary", key="cek")

            for k in FITUR:                       # simpan isian agar bertahan saat pindah halaman
                teks = S.get(f"in_{k}")
                if teks:
                    S["simpan"][k] = teks
                elif f"in_{k}" in S:
                    S["simpan"].pop(k, None)
            if kirim:
                proses_cek(mode)

    with kanan:
        h = S["hasil"]
        if not h:
            html("<div class='panel hasil-anchor'>" + MUAT_OVERLAY +
                 "<div class='panel-atas'><h2 class='fraunces'>Hasil Anda</h2><span class='status-siap'>Menunggu data</span></div>"
                 + gauge(None) +
                 "<div class='langkah'><div><b>1.</b><span>Pilih contoh wine atau isi angka uji lab.</span></div>"
                 "<div><b>2.</b><span>Tekan tombol Cek Kualitas di sebelah kiri.</span></div>"
                 "<div><b>3.</b><span>Skor peluang &amp; simulasi akan tampil di sini.</span></div></div></div>")
        else:
            tampil_hasil(h)

def tampil_hasil(h):
    ambang = muat_model()["ambang"]
    persen = int(round(h["p"] * 100))
    baik = h["p"] >= ambang
    verdict = "Berpotensi baik." if baik else "Kemungkinan biasa."
    html(f"<div class='hasil-biru hasil-anchor'>{MUAT_OVERLAY}<p>Peluang bernilai baik</p><div class='gaugekartu'>{gauge(persen)}</div>"
         f"<div class='verdict'>{verdict}</div><div class='ambang'>Wine dianggap baik bila peluangnya {int(round(ambang*100))}% atau lebih.</div></div>")
    if S.pop("gulir", False):
        gulir_ke_hasil()

    rata = STATS["mean"][h["jenis"]]; sd = STATS["sd"][h["jenis"]]
    item = ""
    for k, delta in h["faktor"]:
        nama, satuan, _, _, _ = FITUR[k]
        x = h["nilai"][k]
        naik = delta > 0
        penanda = "▲ Naik" if naik else "▼ Turun"
        ket = (f"Nilai Anda {fid(x, 4 if k == 'density' else 2)} {satuan}. Rata-rata wine {'merah' if h['jenis']=='red' else 'putih'} "
               f"{fid(rata[k], 4 if k == 'density' else 2)} {satuan}. Zat ini {'menaikkan' if naik else 'menurunkan'} peluang wine Anda dinilai baik "
               f"(sekitar {abs(delta)*100:.0f} poin persen). {PANDUAN[k][1]}")
        item += (f"<details class='kartu'><summary><span>{nama} {kata_level(x, rata[k], sd[k])}</span><span class='sisi'>{penanda}</span></summary>"
                 f"<div class='sub'>{ket}</div></details>")
    with st.container(key="kartu_faktor"):
        html("<h2 class='bagian fraunces'>3 faktor utama</h2><div class='faktor'>" + item + "</div>")

    rata_baik = STATS["mean_baik"][h["jenis"]]
    baris = ""
    for k in GRAFIK:
        nama, satuan, _, _, _ = FITUR[k]
        a, b = h["nilai"][k], rata_baik[k]
        skala = 60 / max(a, b)
        baris += (f"<div class='baris'><div class='nm'>{nama} ({satuan})</div>"
                  f"<div class='bar'><i style='width:{a*skala:.1f}%'></i><span>Anda {fid(a, 2)}</span></div>"
                  f"<div class='bar'><i class='rata' style='width:{b*skala:.1f}%'></i><span>Rata-rata baik {fid(b, 2)}</span></div></div>")
    with st.container(key="kartu_grafik"):
        html("<h2 class='bagian fraunces'>Wine Anda dan rata-rata wine baik</h2><div class='grafik'>" + baris + "</div>")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.button("Cek wine lain  →", type="primary", key="lain", on_click=reset_semua, use_container_width=True)
    with c2:
        st.button("Ubah data", key="ubah", on_click=ubah_data, use_container_width=True)
    simulator(h)
    html("<p class='catatan' style='margin-top:16px'>Alat bantu penyaring awal. Penilaian akhir oleh ahli.</p>")

ARAH = {"Turun": -1, "Tetap": 0, "Naik": 1}

@st.fragment
def simulator(h):
    """Percobaan: pilih Turun / Tetap / Naik untuk tiap zat, lihat peluang berubah. Hanya bagian ini yang dihitung ulang."""
    awal = int(round(h["p"] * 100))
    with st.container(key="kartu_simulator"):
        html("<h2 class='bagian fraunces' style='margin:0 0 12px'>Coba ubah angkanya</h2>")
        html("<p class='catatan'>Ingin tahu apa yang terjadi bila kadar tertentu berbeda? Pilih Turun atau Naik pada zat di bawah, "
             "lalu lihat peluangnya. Ini hanya percobaan, hasil di atas tidak berubah.</p>")
        nilai_sim = dict(h["nilai"])
        for k, langkah in SIM_LANGKAH.items():
            nama, satuan, _, fmt, _ = FITUR[k]
            dec = int(fmt[2])
            with st.container(key=f"isian_sim_{k.replace(' ', '_')}"):
                html(f"<div class='lbl'>{nama} <span class='sat'>({satuan})</span></div>")
                pilih = st.radio(nama, list(ARAH), index=1, horizontal=True, key=f"sim_{k}", label_visibility="collapsed")
                lama = h["nilai"][k]
                baru = float(np.clip(lama + ARAH[pilih] * langkah, *SIM_RANGE[k]))
                nilai_sim[k] = baru
                if pilih == "Tetap":
                    html(f"<p class='catatan'>Tetap {fid(lama, dec)}</p>")
                else:
                    html(f"<p class='catatan'>Dari {fid(lama, dec)} menjadi {fid(baru, dec)}</p>")
        ps = int(round(peluang(nilai_sim, h["jenis"]) * 100))
        selisih = ps - awal
        if selisih > 0:
            kata = f"▲ Naik {selisih} poin dari hasil Anda ({awal}%)"
        elif selisih < 0:
            kata = f"▼ Turun {-selisih} poin dari hasil Anda ({awal}%)"
        else:
            kata = f"Sama dengan hasil Anda ({awal}%)"
        html("<p class='catatan' style='font-weight:600;margin-top:8px'>Peluang bernilai baik jika angkanya diubah</p>")
        html(f"<div class='fraunces' style='font-family:Fraunces,Georgia,serif;font-weight:600;font-size:56px;line-height:1.15;color:{MERAH};margin-bottom:1rem'>{ps}%</div>"
             f"<div class='meter'><i style='width:{ps}%'></i></div>")
        html(f"<p class='catatan' style='font-weight:600'>{kata}</p>")
        st.button("Kembalikan ke angka Anda", key="kembali", on_click=kembalikan_sim, use_container_width=True)

# ---------------------------------------------------------------------------
# Halaman: Panduan Data
# ---------------------------------------------------------------------------
def halaman_panduan():
    html("<div class='kepala-layar'><span class='kepala-kecil'>KAMUS PARAMETER</span>"
         "<h1 class='judul-layar fraunces'>Panduan Data</h1>"
         "<p class='sub-layar'>Penjelasan 11 parameter laboratorium yang digunakan model beserta rentang umum pada dataset Vinho Verde. Klik kartu untuk melihat detail.</p>"
         "<div class='kepala-garis'></div></div>")
    item = ""
    for idx, (k, (nama, satuan, *_rest)) in enumerate(FITUR.items()):
        arti, pengaruh = PANDUAN[k]
        rentang_teks = f"{fid(STATS['p5'][k], 4 if k == 'density' else 2)} sampai {fid(STATS['p95'][k], 4 if k == 'density' else 2)} {satuan}"
        jeda = f"animation-delay:{(idx % 6) * 0.05:.2f}s"
        item += (f"<details class='kartu zat' style='{jeda}'><summary>{nama}</summary><div class='isi'>"
                 f"<div><b>Arti:</b> {arti}</div><div><b>Satuan:</b> {satuan}</div>"
                 f"<div><b>Rentang umum:</b> {rentang_teks}</div><div><b>Pengaruh pada kualitas:</b> {pengaruh}</div></div></details>")
    html(f"<div class='panduan-grid'>{item}</div>")

# ---------------------------------------------------------------------------
# Kerangka: pemuatan, header lengket, navigasi bawah
# ---------------------------------------------------------------------------
JS_UI = r"""(function () {
  var W = window, D = document;
  try {
    if (window.frameElement && window.parent && window.parent.document) {
      W = window.parent;
      D = W.document;
    }
  } catch (err) { W = window; D = document; }
  if (W.__tilikBersih) { try { W.__tilikBersih(); } catch (e) {} }
  var pasang = [], pengamat = [], elemen = [];
  function on(t, ev, fn, o) { t.addEventListener(ev, fn, o); pasang.push([t, ev, fn, o]); }
  var kurangGerak = W.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var halus = W.matchMedia('(hover: hover) and (pointer: fine)').matches;
  var sentuh = W.matchMedia('(pointer: coarse)').matches || ('ontouchstart' in W);
  var utama = function () { return D.querySelector('[data-testid="stMain"]'); };

  /* 1. Scroll reveal: kartu muncul halus saat masuk layar */
  var SEL = '[class*="st-key-kartu_"], details.kartu, .grafik .baris, .kartu-info, .contoh-kartu, .ringkas-strip, .panel';
  if (!kurangGerak && 'IntersectionObserver' in W) {
    D.documentElement.classList.add('rv-siap');
    var io = new W.IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.setAttribute('data-rv', '1'); io.unobserve(e.target); } });
    }, { root: utama() || null, threshold: 0.02, rootMargin: '0px 0px 40px 0px' });
    var urut = 0;
    var tandai = function (el) {
      if (el.nodeType !== 1) return;
      var daftar = [];
      if (el.matches(SEL)) daftar.push(el);
      if (el.querySelectorAll) el.querySelectorAll(SEL).forEach(function (x) { daftar.push(x); });
      daftar.forEach(function (x) {
        if (!x.hasAttribute('data-rv')) {
          x.setAttribute('data-rv', '0');
          x.style.setProperty('--rv-d', ((urut++ % 6) * 0.06) + 's');
          io.observe(x);
        }
      });
    };
    tandai(D.body);
    var mo = new W.MutationObserver(function (ms) {
      urut = 0;
      ms.forEach(function (m) { m.addedNodes.forEach(tandai); });
    });
    mo.observe(D.body, { childList: true, subtree: true });
    pengamat.push(io, mo);
    /* Failsafe: pastikan elemen yang terlihat tidak pernah macet di opacity 0 */
    W.setTimeout(function () {
      D.querySelectorAll('[data-rv="0"]').forEach(function (x) {
        var r = x.getBoundingClientRect();
        if (r.top < (W.innerHeight || 900) + 60) x.setAttribute('data-rv', '1');
      });
    }, 650);
  }

  /* 1b. Feedback loading instan di panel kanan saat klik Cek Kualitas + efek riak klik */
  on(D, 'click', function (e) {
    var anyBtn = e.target.closest && e.target.closest('.stButton > button, [data-testid="stFormSubmitButton"] button');
    if (anyBtn && !kurangGerak) {
      var rk = D.createElement('span');
      rk.className = 'efek-riak';
      rk.style.left = e.clientX + 'px';
      rk.style.top = e.clientY + 'px';
      D.body.appendChild(rk);
      W.setTimeout(function () { if (rk.parentNode) rk.parentNode.removeChild(rk); }, 600);
    }
    var btn = e.target.closest && e.target.closest('[data-testid="stFormSubmitButton"] button');
    if (!btn) return;
    D.querySelectorAll('.panel, .hasil-biru').forEach(function (p) { p.classList.add('sedang-proses'); });
    var mulai = Date.now();
    var cek = W.setInterval(function () {
      var app = D.querySelector('.stApp');
      var jalan = app && app.getAttribute('data-test-script-state') === 'running';
      if (!jalan && Date.now() - mulai > 800) {
        W.clearInterval(cek);
        D.querySelectorAll('.sedang-proses').forEach(function (p) { p.classList.remove('sedang-proses'); });
      }
    }, 150);
  }, true);
  if (halus && !kurangGerak) {
    var MAG = '.stButton > button, [data-testid="stFormSubmitButton"] > button';
    var antri = false, terakhir = null;
    var kembali = function (b) { b.style.removeProperty('--mx'); b.style.removeProperty('--my'); };
    on(D, 'mousemove', function (e) {
      terakhir = e;
      if (antri) return;
      antri = true;
      W.requestAnimationFrame(function () {
        antri = false;
        D.querySelectorAll(MAG).forEach(function (b) {
          var r = b.getBoundingClientRect();
          var dx = terakhir.clientX - (r.left + r.width / 2), dy = terakhir.clientY - (r.top + r.height / 2);
          var batas = Math.min(r.width, r.height) / 2 + 48;
          if (Math.hypot(dx, dy) < batas) {
            b.style.setProperty('--mx', Math.max(-10, Math.min(10, dx * 0.2)) + 'px');
            b.style.setProperty('--my', Math.max(-8, Math.min(8, dy * 0.3)) + 'px');
          } else if (b.style.getPropertyValue('--mx')) { kembali(b); }
        });
      });
    }, { passive: true });
    on(D.documentElement, 'mouseleave', function () { D.querySelectorAll(MAG).forEach(kembali); });
  }

  /* 3. Bottom sheet: penjelasan zat muncul dari bawah */
  var latar = D.createElement('div');
  latar.className = 'bs-latar';
  latar.setAttribute('role', 'dialog');
  latar.setAttribute('aria-modal', 'true');
  latar.setAttribute('aria-hidden', 'true');
  latar.innerHTML = '\x3cdiv class="bs-lembar">\x3cdiv class="bs-pegangan">\x3c/div>\x3cdiv class="bs-lencana">\x3c/div>' +
    '\x3ch3 class="bs-judul">\x3c/h3>\x3cdiv class="bs-isi">\x3c/div>\x3cbutton type="button" class="bs-tutup">Mengerti\x3c/button>\x3c/div>';
  D.body.appendChild(latar);
  elemen.push(latar);
  var lembar = latar.querySelector('.bs-lembar');
  var buka = function (judul, lencana, isi) {
    latar.querySelector('.bs-judul').textContent = judul;
    latar.querySelector('.bs-lencana').textContent = lencana || '';
    latar.querySelector('.bs-lencana').style.display = lencana ? 'inline-block' : 'none';
    latar.querySelector('.bs-isi').innerHTML = isi;
    lembar.scrollTop = 0;
    latar.classList.add('buka');
    latar.setAttribute('aria-hidden', 'false');
    W.setTimeout(function () { latar.querySelector('.bs-tutup').focus({ preventScroll: true }); }, 60);
  };
  var tutup = function () {
    lembar.style.transition = '';
    lembar.style.transform = '';
    latar.classList.remove('buka');
    latar.setAttribute('aria-hidden', 'true');
  };
  on(D, 'click', function (e) {
    var s = e.target.closest && e.target.closest('.faktor details.kartu > summary, details.zat > summary');
    if (!s) return;
    e.preventDefault();
    var d = s.parentElement, nama = s.querySelector('span'), sisi = s.querySelector('.sisi'), isi = d.querySelector('.sub, .isi');
    buka((nama || s).textContent.trim(), sisi ? sisi.textContent.trim() : '', isi ? isi.innerHTML : '');
  }, true);
  on(latar, 'click', function (e) { if (e.target === latar || e.target.classList.contains('bs-tutup')) tutup(); });
  on(D, 'keydown', function (e) { if (e.key === 'Escape') tutup(); });
  var y0 = null, dy = 0;
  on(lembar, 'touchstart', function (e) {
    if (lembar.scrollTop <= 0 || e.target.classList.contains('bs-pegangan')) { y0 = e.touches[0].clientY; dy = 0; lembar.style.transition = 'none'; } else { y0 = null; }
  }, { passive: true });
  on(lembar, 'touchmove', function (e) {
    if (y0 === null) return;
    dy = e.touches[0].clientY - y0;
    if (dy > 0) lembar.style.transform = 'translate(-50%,' + dy + 'px)';
  }, { passive: true });
  on(lembar, 'touchend', function () {
    if (y0 === null) return;
    y0 = null; lembar.style.transition = '';
    if (dy > 90) { tutup(); } else { lembar.style.transform = ''; }
  });

  /* 4. Header lengket: beri bayangan setelah layar digulir */
  var m0 = utama();
  if (m0) {
    on(m0, 'scroll', function () {
      var t = D.querySelector('.st-key-topbar');
      if (t) t.setAttribute('data-gulir', m0.scrollTop > 8 ? '1' : '0');
    }, { passive: true });
  }

  /* 5. Tarik untuk muat ulang (layar sentuh) */
  if (sentuh && m0) {
    var ptr = D.createElement('div');
    ptr.className = 'ptr';
    ptr.innerHTML = '\x3csvg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#03172f" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">\x3cpath d="M12 5v12"/>\x3cpath d="m6 11 6 6 6-6"/>\x3c/svg>';
    D.body.appendChild(ptr);
    elemen.push(ptr);
    var ys = null, tarik = 0, sibuk = false;
    on(m0, 'touchstart', function (e) {
      ys = (m0.scrollTop <= 0 && !sibuk && !latar.classList.contains('buka')) ? e.touches[0].clientY : null;
      tarik = 0;
    }, { passive: true });
    on(m0, 'touchmove', function (e) {
      if (ys === null) return;
      var d = e.touches[0].clientY - ys;
      if (d <= 0 || m0.scrollTop > 0) { if (tarik) { ptr.classList.remove('tarik'); ptr.style.transform = ''; ptr.style.opacity = 0; } tarik = 0; return; }
      tarik = Math.min(d * 0.5, 90);
      ptr.classList.add('tarik');
      ptr.style.opacity = Math.min(tarik / 50, 1);
      ptr.style.transform = 'translateY(' + (tarik - 8) + 'px)';
      ptr.firstChild.style.transform = 'rotate(' + (tarik >= 60 ? 180 : tarik * 2) + 'deg)';
    }, { passive: true });
    on(m0, 'touchend', function () {
      if (ys === null) return;
      ys = null;
      ptr.classList.remove('tarik');
      if (tarik >= 60) {
        sibuk = true;
        ptr.classList.add('muat');
        ptr.style.opacity = 1;
        ptr.style.transform = 'translateY(24px)';
        W.setTimeout(function () { W.location.reload(); }, 700);
      } else { ptr.style.transform = ''; ptr.style.opacity = 0; }
      tarik = 0;
    });
  }

  /* Kolom angka: hanya angka, koma, titik */
  var NUM = '[class*="st-key-isian_"]:not([class*="isian_sim_"]) input';
  var setelNilai = Object.getOwnPropertyDescriptor(W.HTMLInputElement.prototype, 'value').set;
  on(D, 'input', function (e) {
    var t = e.target;
    if (!t || !t.matches || !t.matches(NUM)) return;
    var b = t.value.replace(/[^0-9.,]/g, '');
    if (b !== t.value) { setelNilai.call(t, b); t.dispatchEvent(new W.Event('input', { bubbles: true })); }
  }, true);
  on(D, 'focusin', function (e) {
    var t = e.target;
    if (t && t.matches && t.matches(NUM)) { t.setAttribute('inputmode', 'decimal'); t.setAttribute('maxlength', '10'); t.setAttribute('autocomplete', 'off'); }
  });

  W.__tilikBersih = function () {
    pasang.forEach(function (p) { p[0].removeEventListener(p[1], p[2], p[3]); });
    pengamat.forEach(function (o) { o.disconnect(); });
    elemen.forEach(function (x) { if (x.parentNode) x.parentNode.removeChild(x); });
    D.documentElement.classList.remove('rv-siap');
  };
})();
"""

SPLASH = ("<div class='splash'><div class='logo'><div class='mono'><i class='a'></i><i class='b'></i><i class='c'></i></div><b>Terroir</b></div>"
          "<div class='garis-muat'></div></div>")

def topbar(nama_halaman):
    h = S.get("hasil")
    pil = f"<span class='pil'>Peluang {int(round(h['p'] * 100))}%</span>" if (nama_halaman == "Prediksi" and h) else ""
    with st.container(key="topbar"):
        html(f"<div class='tb'><div class='tb-kiri'><span class='tb-merk'>Terroir</span><span class='tb-pisah'></span>"
             f"<span class='tb-judul'>{nama_halaman}</span></div>{pil}</div>")

def dari_bawah():
    S["halaman"] = S["halaman_bawah"]

def nav_bawah(nama_halaman):
    S["halaman_bawah"] = nama_halaman
    st.radio("Navigasi bawah", HALAMAN, key="halaman_bawah", horizontal=True, label_visibility="collapsed", on_change=dari_bawah)

with st.container(key="sistem"):
    jalankan_js(JS_UI)
    html("<div class='bilah-muat'></div>")
    html(SPLASH)
    if S.get("halaman_lalu") != halaman:
        S["halaman_lalu"] = halaman
        gulir_atas()

topbar(halaman)
{"Beranda": halaman_beranda, "Prediksi": halaman_prediksi, "Panduan Data": halaman_panduan}[halaman]()
nav_bawah(halaman)