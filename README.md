# Terroir — Prediksi Kualitas Wine dari Hasil Uji Lab

Proyek ini membangun model *machine learning* untuk memprediksi apakah suatu wine berpotensi punya kualitas **Baik** (skor sensorik $\ge 7$) atau **Tidak Baik** (skor $< 7$) hanya dari angka-angka hasil uji laboratorium kimianya. Selain eksperimen pemodelan di notebook, hasilnya juga sudah dikemas menjadi aplikasi web interaktif bernama **Terroir** menggunakan Streamlit.

Tujuannya sederhana: membantu penyaringan awal (*screening*) kualitas wine secara cepat berbasis data, sebelum masuk ke penilaian akhir oleh pencicip ahli.

---

## Ringkasan (TL;DR)

- **Dataset:** 6.497 sampel wine Vinho Verde dari Portugal (1.599 wine merah + 4.898 wine putih), lalu dibersihkan dari duplikat menjadi **5.320 data unik**.
- **Masalah utama data:** Kelasnya timpang—hanya **19%** wine yang masuk kategori "Baik".
- **Model akhir:** **Random Forest** yang sudah di-tuning (`max_depth=10`, `min_samples_leaf=4`, `n_estimators=300`) dengan bobot kelas seimbang dan ambang keputusan **56%** (`0.56`).
- **Hasil di data uji (1.064 sampel):** **ROC-AUC 0,853**, **F1-score 0,585**, **Recall 61,4%** (berhasil mendeteksi ~61% wine baik), dan **Precision 55,9%**.
- **Zat paling berpengaruh:** Kadar **alkohol** paling dominan, disusul **densitas**, **keasaman volatil** (bau cuka), dan **klorida** (garam).

---

## 1. Data yang Dipakai & Temuan Awal (EDA)

Data berasal dari dataset publik *Wine Quality* (Cortez et al., 2009) yang terdiri dari `winequality-red.csv` dan `winequality-white.csv`. Kedua file digabung dan diberi kolom penanda `jenis_wine` (`red` / `white`). Setiap baris punya **11 fitur kimia** (seperti alkohol, pH, gula sisa, sulfat, SO2, dan keasaman) serta **1 skor kualitas** (skala 3–9).

Beberapa temuan penting saat kami mengecek isi datanya:

1. **Tidak ada data kosong**, seluruh 6.497 baris terisi lengkap.
2. **Banyak baris duplikat (18,12%):** Ditemukan **1.177 baris kembar** (937 di wine putih, 240 di wine merah). Jika dibiarkan, baris yang sama bisa masuk ke data latih sekaligus data uji dan bikin skor terlihat bagus palsu (*data leakage*). Jadi semua duplikat dihapus di awal, menyisakan **5.320 data unik** (3.961 putih, 1.359 merah).
3. **Skor kualitas sangat menumpuk di tengah:** Sekitar **76,6%** data berada di skor 5 dan 6. Wine skor 3, 4, 8, dan 9 sangat jarang (skor 9 cuma ada 5 botol). Karena sulit melatih klasifikasi banyak kelas di ujung yang datanya minim, target diubah menjadi klasifikasi dua kelas: **Baik (skor $\ge 7$, 19,0%)** vs **Tidak Baik (skor $< 7$, 81,0%)**.
4. **Outlier dipertahankan:** Ada beberapa nilai ekstrem (paling banyak di `citric acid` sekitar 7,8%), tapi nilainya masih masuk akal secara kimia dan wajar karena karakter alami wine merah dan putih memang berbeda. Model berbasis pohon juga relatif tahan terhadap outlier.
5. **Pola awal dari korelasi:** `alcohol` punya hubungan positif paling kuat dengan kualitas (`+0,44`), sedangkan `density` (`-0,31`), `volatile acidity` (`-0,27`), dan `chlorides` (`-0,20`) berkorelasi negatif.

---

## 2. Persiapan Data & Eksperimen yang Dicoba

Sebelum melatih model, data disiapkan dengan beberapa langkah dan uji coba:

- **Pembagian data (60 : 20 : 20):** Data dibagi menjadi **3.192 data latih (train)**, **1.064 data validasi (validation)**, dan **1.064 data uji (test)**. Pembagian memakai stratifikasi gabungan `target + jenis_wine` supaya proporsi wine baik tetap konsisten ~19% di semua bagian.
- **Scaling & Encoding:** Fitur numerik distandarkan (`StandardScaler`) dan `jenis_wine` diubah ke angka (`OneHotEncoder`). Proses `fit` hanya dilakukan di data latih agar tidak ada bocoran informasi dari data validasi maupun uji.
- **Eksperimen SMOTE vs Pembobotan Kelas:** Karena data timpang (19% vs 81%), kami mencoba teknik oversampling **SMOTE** dengan Random Forest. Hasil *5-Fold Cross-Validation* memberi **F1 = 0,529** (Recall 0,567, ROC-AUC 0,844). Pendekatan ini tidak lebih baik daripada `class_weight="balanced"` + tuning (F1 CV 0,535), sehingga **SMOTE tidak dipakai**.
- **Eksperimen Fitur Baru (`rasio_so2_bebas`) & Uji Ablasi:** Kami sempat menambahkan fitur rasio `free sulfur dioxide / total sulfur dioxide` untuk melihat proporsi pengawet aktif. Saat diuji perbandingannya lewat *5-Fold CV*, model dengan fitur ini mendapat **F1 = 0,535** (ROC-AUC 0,840), sedangkan tanpa fitur ini **F1 = 0,542** (ROC-AUC 0,838). Selisihnya di bawah 0,01 sehingga fitur ini tidak memberi lonjakan berarti, tapi tetap dipertahankan di pipeline karena aman dan tidak merugikan model.

---

## 3. Perbandingan Model, Tuning, & Penentuan Ambang

Kami membandingkan model acuan (*Dummy Classifier* yang selalu menebak kelas terbanyak) dengan tiga algoritma utama pada data train (5-Fold CV) dan data validation:

| Model | F1 Train | F1 Validation (@0,5) | Recall Val | Precision Val | ROC-AUC Val | Catatan |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Dummy)** | 0,000 | 0,000 | 0,000 | 0,000 | 0,500 | Cuma menebak "Tidak Baik" |
| **Logistic Regression** | 0,535 | 0,552 | 0,822 | 0,416 | 0,841 | Stabil, tapi sering salah tebak "Baik" |
| **Random Forest (Default)** | 1,000 | 0,469 | 0,342 | 0,750 | 0,849 | *Overfitting* berat (hafal data latih) |
| **Gradient Boosting** | 0,579 | 0,491 | 0,386 | 0,672 | 0,844 | Cukup seimbang |

**Kenapa Random Forest yang dipilih untuk di-tuning?**  
Nilai ROC-AUC ketiga model hampir sama tipis (0,841–0,849). Random Forest dipilih karena mampu menangkap pola non-linear antar zat kimia dan relatif mudah dikendalikan *overfitting*-nya dengan membatasi kedalaman pohon.

### Hasil Setelah Tuning (`RandomizedSearchCV`)
Pencarian parameter terbaik menghasilkan `n_estimators=300`, `max_depth=10`, `min_samples_leaf=4`, dan `max_features=0.5`. Dampaknya langsung terlihat:
- Kesenjangan *overfitting* jauh mengecil: **F1 Train** turun dari `1,000` ke `0,808`, sementara **F1 Validation** naik dari `0,469` ke `0,567` (Recall `0,658`, Precision `0,498`, ROC-AUC `0,847`).

### Penyetelan Ambang Keputusan (*Threshold Tuning*)
Secara bawaan, model menganggap wine "Baik" jika probabilitasnya $\ge 50\%$. Kami menguji berbagai ambang dari `0,10` hingga `0,90` pada data validation dan menemukan titik optimal F1 berada di **ambang `0,56` (56%)**, yang menaikkan F1 Validation menjadi **0,584** (Precision `0,565`, Recall `0,604`).

---

## 4. Hasil Akhir pada Data Uji & Faktor Penentu

Saat diuji pada **1.064 data test** yang benar-benar belum pernah disentuh sebelumnya:

- **F1-score:** `0,585` (95% *bootstrap confidence interval*: `0,528 – 0,635`) — nyaris sama persis dengan skor validation (`0,584`), menandakan model tidak *overfit*.
- **Recall (wine baik terdeteksi):** `61,4%` (124 dari 202 wine baik berhasil tertangkap).
- **Precision (ketepatan tebakan baik):** `55,9%`.
- **ROC-AUC:** `0,853` | **PR-AUC:** `0,589` | **Akurasi:** `83,5%` (di atas baseline `81,0%`).

### Apa yang Paling Memengaruhi Keputusan Model?
Dari *feature importance* Random Forest, urutan kontribusi fiturnya adalah:
1. **`alcohol`** (`0,287`) — paling dominan dengan selisih jauh.
2. **`density`** (`0,111`) — wine berkualitas baik cenderung punya densitas lebih rendah.
3. **`volatile acidity`** (`0,092`) — kadar asam asetat tinggi menurunkan kualitas.
4. **`chlorides`** (`0,070`) dan **`citric acid`** (`0,069`).

Menariknya, `jenis_wine` hanya punya bobot `0,001`. Artinya, penentuan kualitas jauh lebih bergantung pada profil kimianya daripada warna wine-nya.

### Di Mana Model Sering Keliru?
Analisis kesalahan di data validation menunjukkan kesalahan model hampir seluruhnya terjadi di **area abu-abu antara skor 6 dan 7**:
- Dari 94 tebakan *False Positive* (tidak baik tapi disebut baik), **83 di antaranya adalah wine skor 6** (hampir baik) dan 11 skor 5. **Tidak ada satu pun** wine skor 3 atau 4 yang keliru disebut baik.
- Dari 80 *False Negative* (baik tapi terlewat), 68 berasal dari skor 7 dan 12 dari skor 8.

---

## 5. Cara Menjalankan Aplikasi Web (`Terroir`)

Model terbaik beserta ambang keputusan (`0.56`) disimpan dalam `model_kualitas_wine.joblib` dan dijalankan lewat antarmuka Streamlit di `app.py`:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Di dalam aplikasi tersedia 3 halaman utama:
- **Beranda:** Ringkasan cara kerja dan 4 contoh profil wine siap pakai untuk langsung dicoba.
- **Prediksi:** Input parameter lab dalam **Mode Cepat** (4 angka utama; 7 sisanya diisi rata-rata/contoh) atau **Mode Lengkap** (11 angka lab), dilengkapi panel skor probabilitas, 3 faktor utama penentu hasil, grafik perbandingan terhadap rata-rata wine baik, serta **simulator** untuk mencoba menaikkan/menurunkan kadar zat tertentu.
- **Panduan Data:** Penjelasan arti, satuan, dan rentang wajar ke-11 parameter kimia.

---

## Struktur File

- `wine prediction.ipynb` — Notebook lengkap seluruh eksperimen (CRISP-DM: EDA, cleaning, uji SMOTE, ablasi fitur, perbandingan model, tuning, hingga evaluasi).
- `app.py` — Aplikasi web interaktif **Terroir** berbasis Streamlit.
- `model_kualitas_wine.joblib` — Pipeline model terlatih + ambang batas (`0.56`) + daftar fitur.
- `python predict.py` — Contoh skrip singkat untuk melakukan prediksi langsung lewat Python.
- `winequality-red.csv` & `winequality-white.csv` — Dataset mentah Vinho Verde.
- `requirements.txt` — Daftar dependensi library Python.

---

## Keterbatasan

- Model dilatih **hanya menggunakan data wine Vinho Verde (Portugal)**. Jika dipakai untuk jenis anggur atau wilayah lain yang profil kimianya jauh berbeda, hasilnya bisa meleset.
- Faktor non-kimia seperti merek, usia penyimpanan, harga, dan proses penuaan di tong tidak ikut dihitung.
- Perbedaan antara skor 6 dan 7 secara alami bersifat subjektif antar pencicip, sehingga model ini paling tepat digunakan sebagai **alat penyaring awal**, bukan pengganti keputusan akhir ahli.
