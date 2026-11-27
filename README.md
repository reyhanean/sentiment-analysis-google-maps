# Ramayana Sentiment Lab

Analisis sentimen ulasan Google Maps **Ramayana Pasar Minggu** dengan **Complement Naive Bayes**, lengkap dengan aplikasi web Flask untuk melatih model, melihat hasil, memprediksi ulasan baru, dan mengunduh laporan PDF.

> Proyek tugas akhir (skripsi) Teknik Informatika, Universitas Indraprasta PGRI Jakarta.
> Judul: *Analisis Sentimen Pelanggan Terhadap Kepuasan Berbelanja di Ramayana Pasar Minggu Menggunakan Metode Naive Bayes*

---

## Tujuan

Mengelompokkan ulasan pelanggan menjadi tiga sentimen (**Positif, Netral, Negatif**) untuk mengetahui tingkat kepuasan berbelanja, dan membuat alat yang bisa dipakai ulang pada dataset ulasan lain.

## Tools

- **Python**, **pandas**, **scikit-learn** (TF-IDF dan Complement Naive Bayes)
- **Sastrawi** (stopword dan stemming Bahasa Indonesia)
- **Flask** (aplikasi web)
- **Google Colab** (eksperimen dan pelatihan model)

---

## Dataset

Ulasan dikumpulkan dengan scraping dari Google Maps.

| Tahap pembersihan | Jumlah data |
|---|---|
| Ulasan hasil scraping | 3.020 |
| Setelah menghapus ulasan tanpa teks | 1.181 |
| Setelah menghapus duplikat | 1.048 |
| Setelah menghapus teks kosong pasca-preprocessing | **1.040** |

**Pelabelan** otomatis dari rating bintang: 4 sampai 5 = Positif, 3 = Netral, 1 sampai 2 = Negatif.

| Sentimen | Jumlah | Persentase |
|---|---|---|
| Positif | 852 | 81,92% |
| Netral | 113 | 10,87% |
| Negatif | 75 | 7,21% |

Data sangat **tidak seimbang**: hampir seluruh ulasan bernilai positif.

![Distribusi sentimen](static/charts/distribusi.png)

---

## Proses

1. **Scraping** ulasan Google Maps (teks ulasan dan rating bintang).
2. **Pembersihan data:** hapus ulasan kosong dan duplikat.
3. **Preprocessing teks** Bahasa Indonesia (di aplikasi web: case folding, cleansing, normalisasi slang, tokenizing, stopword removal, stemming).
4. **Pelabelan** sentimen dari rating bintang.
5. **Pembagian data** 80:20 secara stratified: **832 data latih** dan **208 data uji**.
6. **Oversampling** acak pada data latih, sehingga setiap kelas menjadi 682 data.
7. **TF-IDF** untuk mengubah teks menjadi fitur numerik.
8. **Pelatihan** Complement Naive Bayes (dipilih dibanding Multinomial Naive Bayes karena lebih tahan terhadap ketidakseimbangan kelas).
9. **Evaluasi** pada 208 data uji: akurasi, precision, recall, F1-score, dan confusion matrix.
10. **Aplikasi web Flask** yang mengotomatiskan seluruh alur di atas.

![Oversampling data latih](static/charts/oversampling.png)

---

## Hasil dan Temuan

Evaluasi pada 208 data uji:

| Metrik | Nilai |
|---|---|
| Akurasi | **71,63%** |
| Precision (weighted) | 79,27% |
| Recall (weighted) | 71,63% |
| F1-score (weighted) | 74,27% |

**Precision per kelas**

| Kelas | Precision |
|---|---|
| Positif | **0,91** |
| Negatif | 0,28 |
| Netral | 0,26 |

![Confusion matrix](static/charts/confusion.png)

**Temuan utama**

- **Pelanggan umumnya puas:** sekitar 82% ulasan positif dan hanya sekitar 7% negatif.
- **Model sangat baik mengenali ulasan Positif** (precision 0,91), tetapi **lemah pada kelas Netral dan Negatif** (precision 0,26 dan 0,28).
- Metrik *weighted* didominasi kelas Positif, jadi angka akurasi terlihat lebih baik daripada kemampuan model mengenali keluhan.

---

## Kata Dominan per Sentimen

![Top 20 kata](static/charts/top_words.png)

| Positif | Netral | Negatif |
|---|---|---|
| ![Word cloud positif](static/charts/wordcloud_positif.png) | ![Word cloud netral](static/charts/wordcloud_netral.png) | ![Word cloud negatif](static/charts/wordcloud_negatif.png) |

Dibaca dari word cloud:

| Sentimen | Kata yang menonjol | Makna yang mungkin |
|---|---|---|
| Positif | bagus, tempat, belanja | Pelanggan memuji barang dan kenyamanan tempat belanja |
| Netral | lengkap, lumayan, panas | Barang cukup lengkap, tetapi pengalaman dinilai biasa saja dan ada keluhan ruangan panas |
| Negatif | kasir, layan, jam, malah | Keluhan terkait kasir dan pelayanan, kemungkinan antrean atau lama menunggu |

Kata "nya" muncul menonjol di ketiga kelas dan nama toko "ramayana" juga sering muncul. Keduanya tidak membantu membedakan sentimen, sehingga layak dimasukkan ke daftar stopword tambahan.

---
##**Perancangan Sistem**

Aplikasi dirancang dengan UML. Berikut tiga diagram utamanya.

### Use Case Diagram

![Use Case Diagram](docs/uml/usecase%20diagram.png)

Pengguna dapat mendaftar dan masuk ke sistem, mengunggah dataset ulasan, dan melatih model Complement Naive Bayes. Hasil evaluasi ditampilkan di dashboard (distribusi sentimen, confusion matrix, 20 kata teratas, word cloud) dan dapat diunduh sebagai laporan PDF. Pengguna juga dapat memprediksi sentimen ulasan baru.

### Activity Diagram: Proses dan Latih Model

![Activity Diagram](docs/uml/activity%20diagram.png)

Sistem memvalidasi format dan kolom CSV, membersihkan data, lalu memeriksa kecukupan jumlah data. Jika valid, sistem menjalankan preprocessing, pelabelan, pembagian data 80:20 dengan oversampling, ekstraksi TF-IDF, dan pelatihan model. Jika tidak valid atau data kurang, sistem menampilkan pesan error.

### Sequence Diagram: Proses dan Latih Model

![Sequence Diagram](docs/uml/sequence%20diagram.png)

Alur permintaan dari halaman dashboard ke aplikasi (`POST /upload`), proses pelatihan, penyimpanan model, sampai pengguna diarahkan ke dashboard.

## Insight

### Untuk bisnis

- **Kekuatan:** ulasan positif menyoroti barang yang bagus dan kenyamanan tempat belanja, jadi kualitas barang dan penataan toko perlu dipertahankan.
- **Keluhan utama di kasir dan pelayanan:** kemungkinan terkait antrean atau waktu tunggu. Rekomendasi: tambah kasir pada jam ramai, pantau waktu antre, dan beri pelatihan pelayanan.
- **Pelanggan netral:** barang dinilai lengkap tetapi belum istimewa, dan kenyamanan ruangan (pendingin udara dan sirkulasi) layak dicek.
- **Keluhan bisa ditindaklanjuti:** ulasan negatif hanya sekitar 7%, cukup sedikit untuk dibaca dan dikelompokkan tiap bulan.
- **Pemantauan otomatis:** model dapat menyaring ulasan baru dan memberi sinyal saat proporsi ulasan negatif naik. Karena precision kelas negatif masih rendah (0,28), hasilnya perlu diverifikasi manual.

### Untuk model

- **Kelas minoritas adalah kelemahan utama.** Hanya ada 113 data netral dan 75 data negatif dari 1.040 data. Oversampling menyeimbangkan jumlah data latih, tetapi hanya menggandakan data yang ada, jadi tidak menambah variasi bahasa.
- **Data uji kelas minoritas sangat sedikit** (sekitar 23 netral dan 15 negatif dari 208 data), sehingga metrik kedua kelas itu tidak stabil dan sebaiknya dibaca sebagai gambaran umum, bukan angka pasti.

## Keterbatasan

- Label sentimen berasal dari **rating bintang**, bukan anotasi manual, sehingga rating dan isi teks bisa saja tidak sejalan.
- Data hanya dari **satu lokasi** (Ramayana Pasar Minggu), jadi hasilnya belum tentu berlaku untuk toko lain.
- Jumlah data bersih relatif kecil (1.040 ulasan).
- Makna kata dominan masih tafsiran dari word cloud, belum diverifikasi dengan membaca ulasan aslinya.

## Saran Pengembangan

- Menambah data ulasan negatif dan netral (rentang waktu lebih panjang atau lokasi sejenis).
- Melabeli sebagian data secara manual untuk memeriksa kualitas label dari rating.
- Menambahkan stopword khusus ("nya", nama toko) lalu membandingkan hasilnya.
- Mencoba pembobotan kelas (*class weight*), augmentasi teks, atau model lain, lalu membandingkan metrik per kelas.

---

## Aplikasi Web

### Struktur (cuma 4 file inti)

```
ramayana_app/
├── core.py          <- OTAK: preprocessing, training, evaluasi, prediksi
├── app.py           <- INTERFACE: Flask (login/register, upload, dashboard, prediksi)
├── report_pdf.py    <- Generator laporan PDF
├── requirements.txt
├── templates/       <- 4 halaman HTML (login, register, dashboard, base)
├── static/          <- CSS, JS, dan grafik hasil (otomatis terisi)
└── storage/         <- model, dataset, database login (otomatis terisi)
```

### Cara Menjalankan

```
cd sentiment-analysis-google-maps
pip install -r requirements.txt
python app.py
```

Buka `http://127.0.0.1:5000` di browser.

### Cara Pakai

1. **Daftar akun** lalu **login**.
2. Di halaman utama, **upload file CSV mentah** (kolom teks ulasan + rating bintang 1-5, nama kolom bebas — sistem otomatis mendeteksi `text` / `ulasan` / `review` dan `stars` / `rating` / `bintang`).
3. Klik **"Proses & Latih Model"**. Sistem akan otomatis:
   - Membersihkan data (hapus kosong & duplikat)
   - Menjalankan 6 tahap preprocessing (case folding, cleansing, normalisasi slang, tokenizing, stopword removal, stemming)
   - Labeling otomatis dari rating bintang (1-2=Negatif, 3=Netral, 4-5=Positif)
   - Split 80/20, oversampling, TF-IDF, training ComplementNB (alpha=0.3)
   - Ini bisa memakan waktu beberapa menit tergantung ukuran dataset (tahap stemming paling lama).
4. Dashboard otomatis terisi: ringkasan metrik, tabel classification report, grafik distribusi sentimen, confusion matrix, grafik oversampling, top 20 kata, dan word cloud per kelas.
5. Coba **prediksi ulasan baru** di bagian bawah halaman.
6. Klik **"Unduh Laporan PDF"** untuk mendapat laporan siap cetak, lengkap dengan tanggal dan kolom tanda tangan.

### Catatan

- Setiap kali upload dataset baru, model lama otomatis ditimpa dengan yang baru.
- Minimal dataset: ±30 baris, dengan minimal 5 baris per kelas sentimen (Positif/Netral/Negatif) setelah preprocessing.
- Kalau nama kolom di CSV kamu tidak dikenali otomatis, ganti dulu nama kolomnya jadi `text` dan `stars`, atau edit fungsi `find_column()` di `core.py`.
- Aturan konversi bintang→label ada di fungsi `labeling()` di `core.py`, gampang diubah kalau perlu.

---

## Pembuat

**Muhamad Rayhan**, Teknik Informatika, Universitas Indraprasta PGRI Jakarta

- GitHub: [reyhanean](https://github.com/reyhanean)
- LinkedIn: [Muhamad Rayhan](https://linkedin.com/in/muhamad-rayhan-182432237)
