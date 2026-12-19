"""Do va so sanh ngu dieu/nhip/tieng hit giua mot ban doc ung vien va ban tham chieu (vd ElevenLabs).

Khong can nghe: moi chi so la con so de lap lai duoc.
  * f0_stats           cao do (Hz) va do dao dong (ban cung) cua mot doan
  * speech_rate        ky tu tren giay
  * silence_stats      ty le im lang, so/do dai khoang nghi
  * band_levels / envelope / breath_distance   pho 1/3 octave + bao ngoai, de so tieng hit/tho
  * compare_sentences  bang so sanh tung cau + diem tong hop (cang thap cang gan tham chieu)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

CENTERS = np.array([125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500,
                    3150, 4000, 5000, 6300, 8000, 10000], dtype=float)


def _mono(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    return w if w.ndim == 1 else w.mean(axis=1)


def rms_dbfs(w: np.ndarray) -> float:
    w = _mono(w)
    return float(20 * np.log10(np.sqrt((w ** 2).mean()) + 1e-9))


def f0_stats(w: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 400.0) -> Dict[str, float]:
    """Trung vi F0 (Hz), do lech chuan va khoang p5-p95 (ban cung) tren cac frame co thanh."""
    import librosa
    y = librosa.resample(_mono(w), orig_sr=sr, target_sr=16000)
    f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=160)
    f = f0[~np.isnan(f0)]
    if len(f) < 10:
        return dict(median=0.0, std_st=0.0, range_st=0.0, voiced=float(len(f)))
    st = 12 * np.log2(f / np.median(f))
    return dict(median=float(np.median(f)), std_st=float(st.std()),
                range_st=float(np.percentile(st, 95) - np.percentile(st, 5)), voiced=float(len(f)))


def speech_rate(text: str, duration: float) -> float:
    return len(text) / duration if duration > 0 else 0.0


def silence_stats(w: np.ndarray, sr: int, rel_db: float = -35.0, min_pause: float = 0.25) -> Dict[str, float]:
    import librosa
    y = librosa.resample(_mono(w), orig_sr=sr, target_sr=16000)
    hop = 160
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=640, hop_length=hop)[0] + 1e-9)
    sil = db < np.percentile(db, 95) + rel_db
    pauses, run = [], 0
    for s in sil:
        if s:
            run += 1
        else:
            if run * hop / 16000 >= min_pause:
                pauses.append(run * hop / 16000)
            run = 0
    return dict(silence_pct=float(100 * sil.mean()), n_pauses=float(len(pauses)),
                mean_pause=float(np.mean(pauses)) if pauses else 0.0, max_pause=float(max(pauses)) if pauses else 0.0)


def band_levels(w: np.ndarray, sr: int) -> np.ndarray:
    """Muc nang luong theo dai 1/3 octave (dB), tuong doi so voi dai manh nhat."""
    from scipy.signal import welch
    f, p = welch(_mono(w), fs=sr, nperseg=2048)
    out = np.array([10 * np.log10(p[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() + 1e-18) for c in CENTERS])
    return out - out.max()


def envelope(w: np.ndarray, bins: int = 12) -> np.ndarray:
    w = _mono(w)
    n = max(len(w) // bins, 1)
    e = np.array([20 * np.log10(np.sqrt((w[i * n:(i + 1) * n] ** 2).mean()) + 1e-9) for i in range(bins)])
    return e - e.max()


def breath_distance(cand: np.ndarray, ref: np.ndarray, sr_c: int, sr_r: Optional[int] = None) -> float:
    """Khoang cach (dB, trung binh) giua 2 tieng hit/tho: pho + bao ngoai + chenh muc. 0 = giong het."""
    sr_r = sr_r or sr_c
    return float(np.abs(band_levels(cand, sr_c) - band_levels(ref, sr_r)).mean()
                 + 0.5 * np.abs(envelope(cand) - envelope(ref)).mean()
                 + 0.3 * abs(rms_dbfs(cand) - rms_dbfs(ref)))


@dataclass
class SentenceRef:
    text: str
    start: float
    end: float


def compare_sentences(cand: np.ndarray, sr_c: int, ref: np.ndarray, sr_r: int,
                      sentences: Sequence[SentenceRef], cand_sentences: Optional[Sequence[SentenceRef]] = None) -> List[dict]:
    """So tung cau: F0, dao dong, toc do. ``cand_sentences`` mac dinh = cung moc thoi gian voi ban tham chieu
    (dung cho ban doc o che do timeline)."""
    cs = cand_sentences or sentences
    rows = []
    for i, (r, c) in enumerate(zip(sentences, cs)):
        fr = f0_stats(_mono(ref)[int(r.start * sr_r): int(r.end * sr_r)], sr_r)
        fc = f0_stats(_mono(cand)[int(c.start * sr_c): int(c.end * sr_c)], sr_c)
        rows.append(dict(i=i, text=r.text, f0_ref=fr["median"], f0_cand=fc["median"],
                         d_f0_st=(12 * np.log2(fc["median"] / fr["median"]) if fr["median"] and fc["median"] else 0.0),
                         range_ref=fr["range_st"], range_cand=fc["range_st"],
                         cps_ref=speech_rate(r.text, r.end - r.start), cps_cand=speech_rate(r.text, c.end - c.start)))
    return rows


def score(rows: Sequence[dict]) -> Dict[str, float]:
    """Diem tong hop (thap = gan tham chieu): |lech F0| trung binh (ban cung) va |lech dao dong| trung binh."""
    d_f0 = [abs(r["d_f0_st"]) for r in rows if r["f0_ref"] and r["f0_cand"]]
    d_rng = [abs(r["range_cand"] - r["range_ref"]) for r in rows if r["f0_ref"] and r["f0_cand"]]
    return dict(mean_abs_d_f0_st=float(np.mean(d_f0)) if d_f0 else 0.0,
                mean_abs_d_range_st=float(np.mean(d_rng)) if d_rng else 0.0, n=float(len(d_f0)))
