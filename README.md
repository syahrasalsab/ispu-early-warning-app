# Peringatan Dini ISPU Jakarta

Aplikasi web untuk memprediksi **kategori ISPU Jakarta besok** (Baik / Sedang / Tidak sehat) dari kondisi udara hari ini.
Dibuat untuk Tugas Besar Machine Learning Part 3.

- Nama: Syahra Salsabilla
- NPM: 202343501415
- Kelas: R7R, Universitas Indraprasta PGRI

## Teknologi
- Model: XGBoost hasil tuning (dilatih di Google Colab, `model/model.joblib`, dipakai aplikasi lewat `model/model_portable.npz`)
- Backend: Python, FastAPI
- Antarmuka: Vue.js (satu halaman, `static/index.html`)
- Data latih: Kaggle, *Air Quality Index in Jakarta* (senadu34), data asli Satu Data Jakarta

## Struktur folder
```
app/            kode backend (main.py = API, predictor.py = logika prediksi)
static/         antarmuka web (index.html, style.css)
model/          model.joblib (hasil unduhan dari Colab)
requirements.txt
```

## Cara menjalankan (Windows, paling mudah)
Klik dua kali **jalankan.bat**. Browser terbuka otomatis (penggunaan pertama butuh beberapa menit untuk memasang library).

## Cara menjalankan (manual)
1. File model sudah termasuk di proyek ini (folder `model/`).
2. Buka terminal di folder proyek, lalu:
```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload
```
3. Buka http://127.0.0.1:8000 di browser (butuh internet karena Vue dimuat dari CDN).

## Cara memakai
Pilih stasiun dan tanggal, isi nilai polutan hari ini (kosong = diisi median stasiun), lalu tekan **Prediksi besok**.
Opsional: isi data 2 hari sebelumnya untuk rata-rata 3 hari. Tombol contoh mengisi data otomatis.

## Tentang file model
- `model/model.joblib`: model XGBoost hasil tuning yang diunduh dari Google Colab (Part 2).
- `model/model_portable.npz`: isi pohon-pohon model yang sama persis, diekspor ke format numpy supaya aplikasi bisa berjalan
  tanpa memasang XGBoost atau scikit-learn (menghindari ketidakcocokan versi library). Aplikasi memakai file ini.

## Catatan
Hasil prediksi berasal dari model machine learning dan bukan data resmi pemerintah.
