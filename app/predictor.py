"""Logika prediksi. Memuat model PyTorch (model/model.pth) hasil training di Google Colab.
Bobot jaringan dibaca dengan torch.load, lalu perhitungan maju (forward) dilakukan dengan numpy."""
from datetime import date
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.pth"
POLUTAN = ["pm25", "pm10", "so2", "co", "o3", "no2"]

SARAN = {
    "Baik": "Udara baik. Aktivitas di luar ruangan aman dilakukan.",
    "Sedang": "Udara sedang. Kelompok sensitif sebaiknya mengurangi aktivitas berat di luar ruangan.",
    "Tidak sehat": "Udara tidak sehat. Gunakan masker saat bepergian, kelompok sensitif tetap di dalam ruangan, "
                   "dan sekolah dianjurkan memakai kegiatan dalam ruangan.",
}


class Predictor:
    def __init__(self, path=MODEL_PATH, paket=None):
        if paket is None:
            if not Path(path).exists():
                raise FileNotFoundError("File model.pth tidak ditemukan di folder model/.")
            import torch
            paket = torch.load(path, map_location="cpu", weights_only=True)
        arr = lambda t: np.asarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t, dtype=np.float32)
        sd = paket["state_dict"]
        idx = sorted({int(k.split(".")[1]) for k in sd if k.endswith(".weight")})
        self.layers = [(arr(sd[f"net.{i}.weight"]), arr(sd[f"net.{i}.bias"])) for i in idx]
        self.mean, self.std = arr(paket["mean"]), arr(paket["std"])
        self.fitur = [str(f) for f in paket["fitur"]]
        self.kelas = [str(k) for k in paket["kelas"]]
        self.med_stn = paket["median_stasiun"]
        self.med_umum = paket["median_umum"]
        self.stasiun = [f[4:] for f in self.fitur if f.startswith("stn_")]

    def meta(self):
        return {"stasiun": self.stasiun, "polutan": POLUTAN, "kelas": self.kelas}

    def _median(self, stasiun, kolom):
        sumber = self.med_stn[stasiun] if stasiun in self.med_stn else self.med_umum
        return float(sumber[kolom])

    @staticmethod
    def kategori_dari_nilai(nilai_maks):
        if nilai_maks <= 50:
            return 0
        if nilai_maks <= 100:
            return 1
        return 2

    def _proba(self, x):
        """Forward neural network: standarisasi -> (Linear + ReLU)... -> Linear -> softmax."""
        h = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        h = h.astype(np.float64)
        e = np.exp(h - h.max())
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
