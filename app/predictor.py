"""Logika prediksi. Memuat model XGBoost hasil Colab yang sudah diekspor ke model/model_portable.npz
(isi pohon-pohonnya sama persis dengan model.joblib) dan menghitungnya dengan numpy,
sehingga tidak bergantung pada versi XGBoost atau scikit-learn di komputer pengguna."""
from datetime import date
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model_portable.npz"
POLUTAN = ["pm25", "pm10", "so2", "co", "o3", "no2"]

SARAN = {
    "Baik": "Udara baik. Aktivitas di luar ruangan aman dilakukan.",
    "Sedang": "Udara sedang. Kelompok sensitif sebaiknya mengurangi aktivitas berat di luar ruangan.",
    "Tidak sehat": "Udara tidak sehat. Gunakan masker saat bepergian, kelompok sensitif tetap di dalam ruangan, "
                   "dan sekolah dianjurkan memakai kegiatan dalam ruangan.",
}


class Predictor:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError("File model tidak ditemukan di folder model/.")
        z = np.load(path, allow_pickle=False)
        self.left, self.right = z["left"], z["right"]
        self.feat, self.thr = z["feat"], z["thr"]
        self.default_left, self.value = z["default_left"], z["value"]
        self.roots, self.tree_class = z["roots"], z["tree_class"]
        self.base_score = z["base_score"]
        self.fitur = [str(f) for f in z["fitur"]]
        self.kelas = [str(k) for k in z["kelas"]]
        self.med_cols = [str(c) for c in z["med_cols"]]
        self.med_index = [str(s) for s in z["med_stasiun"]]
        self.med_matrix, self.med_umum = z["med_matrix"], z["med_umum"]
        self.stasiun = [f[4:] for f in self.fitur if f.startswith("stn_")]

    def meta(self):
        return {"stasiun": self.stasiun, "polutan": POLUTAN, "kelas": self.kelas}

    def _median(self, stasiun, kolom):
        j = self.med_cols.index(kolom)
        if stasiun in self.med_index:
            return float(self.med_matrix[self.med_index.index(stasiun), j])
        return float(self.med_umum[j])

    @staticmethod
    def kategori_dari_nilai(nilai_maks):
        if nilai_maks <= 50:
            return 0
        if nilai_maks <= 100:
            return 1
        return 2

    def _proba(self, x):
        """Menelusuri seluruh pohon XGBoost, menjumlahkan nilai daun per kelas, lalu softmax."""
        x = np.asarray(x, dtype=np.float32)
        cur = self.roots.copy()
        while True:
            kiri = self.left[cur]
            daun = kiri < 0
            if daun.all():
                break
            v = x[self.feat[cur]]
            ke_kiri = np.where(np.isnan(v), self.default_left[cur], v < self.thr[cur])
            cur = np.where(daun, cur, np.where(ke_kiri, kiri, self.right[cur]))
        margin = self.base_score.copy()
        np.add.at(margin, self.tree_class, self.value[cur].astype(np.float64))
        e = np.exp(margin - margin.max())
        return e / e.sum()

    def prediksi(self, stasiun, tanggal, hari_ini, sebelumnya=None):
        """hari_ini: dict polutan -> nilai (boleh None). sebelumnya: list dict (maks 2 hari sebelumnya)."""
        if stasiun not in self.stasiun:
            raise ValueError(f"Stasiun '{stasiun}' tidak dikenal. Pilihan: {self.stasiun}")
        bulan = tanggal.month if isinstance(tanggal, date) else int(tanggal)

        nilai = {}
        for c in POLUTAN:
            v = hari_ini.get(c)
            nilai[c] = float(v) if v is not None else self._median(stasiun, c)

        fitur = dict(nilai)
        fitur["max"] = max(nilai.values())
        for c in POLUTAN:
            seri = [nilai[c]] + [float(h[c]) for h in (sebelumnya or []) if h.get(c) is not None]
            fitur[c + "_avg3"] = float(np.mean(seri[:3]))
        fitur["bulan"] = bulan
        kat_ini = self.kategori_dari_nilai(fitur["max"])
        fitur["kat_ini"] = kat_ini

        x = [fitur.get(f, 1.0 if f == "stn_" + stasiun else 0.0) for f in self.fitur]
        proba = self._proba(x)
        idx = int(np.argmax(proba))
        nama = self.kelas[idx]
        return {
            "prediksi_besok": nama,
            "kategori_hari_ini": self.kelas[kat_ini],
            "nilai_maks_hari_ini": round(fitur["max"], 1),
            "probabilitas": {k: round(float(p), 4) for k, p in zip(self.kelas, proba)},
            "saran": SARAN.get(nama, ""),
        }
