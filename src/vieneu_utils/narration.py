"""Doc truyen/podcast nhieu cau bang VieNeu: xu ly tag, nhip, khoang nghi, tieng hit.

Dung ``narrate(tts, text, voice="Quang Toản")``. Tag kieu ElevenLabs duoc doi qua ``tag_adapter``; moi cau duoc
sinh rieng, cat im lang thua, chinh toc do theo trang thai (hoac theo ``timeline`` tham chieu), roi dat vao dong
thoi gian voi khoang nghi on dinh.

Che do ``timeline``: neu co bang thoi gian cua mot ban doc tham chieu (vd ElevenLabs), moi cau duoc dat dung
moc bat dau va keo/gian den thoi luong tuong ung (kep trong ``Pacing.min_rate..max_rate``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .tag_adapter import DEFAULT_STATE, Unit, plan


@dataclass
class Pacing:
    sentence_gap: float = 0.40       # trung binh ElevenLabs: 0.39s
    paragraph_gap: float = 0.55
    dialogue_gap: float = 0.45
    event_lead: float = 0.15
    min_rate: float = 0.85
    max_rate: float = 1.18
    edge_pad: float = 0.06
    max_inner_silence: float = 0.45  # khoang lang trong cau dai hon muc nay se bi rut
    keep_inner_silence: float = 0.34
    trim_rel_db: float = -38.0       # nguong im lang so voi dinh cua cau
    breath_duration: float = 0.88
    breath_lead: float = 0.5         # tieng hit bat dau sau loi noi truoc 0.5s (ElevenLabs: 0.52s)
    breath_tail: float = 0.2         # nghi them sau tieng hit truoc khi vao cau
    breath_level_db: float = -42.4   # RMS dBFS; ElevenLabs: ~22 dB duoi loi noi (RMS -20)
    target_rms_db: float = -20.0
    tail: float = 0.3


@dataclass
class Timing:
    """Moc thoi gian (giay) cua mot cau trong ban tham chieu."""
    start: float
    end: float
    gap_before: float = 0.0


@dataclass
class NarrationResult:
    audio: np.ndarray
    sample_rate: int
    units: List[Unit] = field(default_factory=list)
    removed_tags: List[str] = field(default_factory=list)
    variants_used: Dict[int, str] = field(default_factory=dict)  # chi so cau -> ten giong bien the da dung


def tighten(w: np.ndarray, sr: int, p: Pacing = Pacing()) -> np.ndarray:
    """Cat im lang dau/cuoi cau (chua ``edge_pad``) va rut khoang lang trong cau qua dai."""
    hop = max(int(sr * 0.01), 1)
    n = len(w) // hop
    if n == 0:
        return w.astype(np.float32)
    fr = w[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    act = db > (db.max() + p.trim_rel_db)
    idx = np.where(act)[0]
    if len(idx) == 0:
        return w.astype(np.float32)
    out, i = [], int(idx[0])
    last = int(idx[-1])
    while i <= last:
        j = i
        if act[i]:
            while j <= last and act[j]:
                j += 1
            out.append(w[i * hop: j * hop])
        else:
            while j <= last and not act[j]:
                j += 1
            run = (j - i) * hop
            keep = int(p.keep_inner_silence * sr) if run > p.max_inner_silence * sr else run
            out.append(w[i * hop: i * hop + keep])
        i = j
    pad = np.zeros(int(p.edge_pad * sr), dtype=np.float32)
    return np.concatenate([pad, *out, pad]).astype(np.float32)


# Tham so fit theo tieng hit trong ban ElevenLabs (xem prosody_eval.breath_distance): sai so pho+bao ngoai 4.5 dB,
# so voi 22.4 dB cua ban nhieu loc 700-5000Hz cu.
_BREATH_F_LO, _BREATH_F_HI, _BREATH_SLOPE = 211.0, 5955.0, -0.6   # Hz, Hz, dB/octave quanh 1kHz
_BREATH_ATTACK, _BREATH_DECAY_DB, _BREATH_RELEASE = 0.07, 10.5, 0.30


def synth_breath(sr: int, duration: float = 0.88, level_db: float = -42.4, seed: int = 7) -> np.ndarray:
    """Tieng hit tong hop: nhieu trang tao hinh pho (211-5955Hz), tang nhanh (7%), giam 10.5 dB roi tat (30% cuoi).

    ``level_db`` la muc RMS (dBFS) cua tieng hit; ElevenLabs dat ~ -42 dB so voi loi noi ~ -20 dB.
    """
    n = max(int(sr * duration), 8)
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    H = 10 ** (_BREATH_SLOPE * np.log2(np.maximum(f, 40) / 1000) / 20)
    H = H / np.sqrt(1 + (f / _BREATH_F_HI) ** 16) / np.sqrt(1 + (_BREATH_F_LO / np.maximum(f, 1)) ** 8)
    x = np.fft.irfft(X * H, n)
    t = np.linspace(0, 1, n)
    atk, rel = _BREATH_ATTACK, _BREATH_RELEASE
    env_db = np.where(t < atk, -30 * (1 - t / atk), -_BREATH_DECAY_DB * ((t - atk) / (1 - atk - rel)).clip(0, 1))
    env = 10 ** (env_db / 20)
    tail = t > 1 - rel
    env[tail] *= np.linspace(1, 0, int(tail.sum())) ** 2
    x = x * env
    return (x / (np.sqrt((x ** 2).mean()) + 1e-9) * 10 ** (level_db / 20)).astype(np.float32)


def change_speed(w: np.ndarray, rate: float) -> np.ndarray:
    """Doi toc do giu nguyen cao do (rate > 1 nhanh hon). Can librosa; khong co thi tra nguyen ban."""
    if abs(rate - 1.0) < 1e-3:
        return w
    try:
        import librosa
    except ImportError:  # pragma: no cover
        return w
    return librosa.effects.time_stretch(w.astype(np.float32), rate=rate)


def _rms_norm(w: np.ndarray, db: float) -> np.ndarray:
    r = np.sqrt((w ** 2).mean()) + 1e-9
    return (w * 10 ** ((db - 20 * np.log10(r)) / 20)).astype(np.float32)


def _resolve_voice(tts: Any, voice: Union[None, str, Dict[str, Any]]) -> Any:
    if isinstance(voice, dict):
        return voice
    return tts.get_preset_voice(voice)  # ten preset, hoac None -> giong mac dinh


def _preset_ids(tts: Any) -> set:
    try:
        return {vid for _, vid in tts.list_preset_voices()}
    except Exception:
        return set()


def _pick_variant(voice: Union[None, str, Dict[str, Any]], state: Optional[str],
                  variants: Optional[Dict[str, str]], auto: bool, available: set) -> Optional[str]:
    """Ten giong bien the cho trang thai ``state``: uu tien ``variants`` ro rang, roi toi quy uoc ``"<giong>/<state>"``."""
    if not state:
        return None
    if variants and variants.get(state) in available:
        return variants[state]
    if auto and isinstance(voice, str) and f"{voice}/{state}" in available:
        return f"{voice}/{state}"
    return None


def _timbre_weight(timbre: Union[str, float]) -> float:
    if timbre == "base":
        return 0.0
    if timbre == "variant":
        return 1.0
    w = float(timbre)
    if not 0.0 <= w <= 1.0:
        raise ValueError("timbre phai la 'base', 'variant' hoac so trong [0, 1]")
    return w


def _variant_voice(tts: Any, vname: str, base: Any, w: float) -> Any:
    """Giong cho cau co bien the: lay ``codes`` (mau ngu dieu) cua ref cam xuc; am sac (speaker_emb) tron
    ``(1-w)*goc + w*bien_the``. w=0 giu nguyen am sac goc (dong nhat nhat), w=1 dung nguyen bien the
    (cam xuc/cao do manh nhat nhung de nghe nhu nguoi khac)."""
    vv = tts.get_preset_voice(vname)
    if w >= 1.0 or not (isinstance(vv, dict) and isinstance(base, dict)) or base.get("speaker_emb") is None:
        return vv
    vv = dict(vv)
    try:
        b = np.asarray(base["speaker_emb"], dtype=np.float32)
        x = np.asarray(vv["speaker_emb"], dtype=np.float32)
        if b.shape != x.shape:
            raise ValueError
        m = (1 - w) * b + w * x
        vv["speaker_emb"] = (m / (np.linalg.norm(m) + 1e-9) * np.linalg.norm(b)).astype(np.float32)
    except (ValueError, TypeError):
        vv["speaker_emb"] = base["speaker_emb"]
    return vv


def narrate(tts: Any, text: str, voice: Union[None, str, Dict[str, Any]] = None, *,
            title: str = "", default=DEFAULT_STATE, pacing: Optional[Pacing] = None,
            timeline: Optional[Sequence[Timing]] = None, sample_rate: Optional[int] = None,
            variants: Optional[Dict[str, str]] = None, auto_variants: bool = True,
            timbre: Union[str, float] = "base", join_line: bool = True) -> NarrationResult:
    """Doc ``text`` (co tag) bang ``tts`` va tra ve audio da dat nhip.

    ``voice``: ten preset (``"Quang Toản"``), dict giong, hoac None (giong mac dinh).
    ``timeline``: tuy chon, phai cung so cau voi ``plan(text, title=title).units``.
    ``variants``: ``{"happy": "Ten giong happy", ...}`` - tag trang thai doi sang giong clone tu ref co cam xuc do.
    ``auto_variants``: neu bat, tu tim giong ten ``"<voice>/<state>"`` (vd ``"Quang Toản/happy"``). Cau co bien the dung
    giong do voi toc do 1.0 (ref da mang nhip va cao do); thieu bien the thi roi ve doi toc do + temperature.
    ``timbre``: ``"base"`` (mac dinh) giu am sac giong goc cho cau bien the; ``"variant"`` dung am sac cua ref;
    so trong [0, 1] tron giua hai (vd 0.5).
    ``join_line``: sinh MOT LAN cac cau lien tiep cung dong va cung giong (ngu dieu lien mach, khong nghe nhu ghep).
    """
    pc = pacing or Pacing()
    tw = _timbre_weight(timbre)
    sr = int(sample_rate or getattr(tts, "sample_rate", 48000))
    pl = plan(text, default=default, title=title)
    if timeline is not None and len(timeline) != len(pl.units):
        raise ValueError(f"timeline co {len(timeline)} cau nhung van ban co {len(pl.units)} cau")
    v = _resolve_voice(tts, voice)
    available = _preset_ids(tts) if (variants or auto_variants) else set()
    used: Dict[int, str] = {}

    # 1) chon giong/temperature/toc do cho tung cau
    picks = []
    for i, u in enumerate(pl.units):
        vname = _pick_variant(voice, u.state, variants, auto_variants, available)
        if vname:
            used[i] = vname
            picks.append((vname, _variant_voice(tts, vname, v, tw), default[1], 1.0))
        else:
            picks.append((None, v, u.temperature, u.rate))

    # 2) gom cau thanh nhom: cung dong, cung giong, cung temperature/toc do, khong co nghi/hit xen giua
    groups: List[List[int]] = []
    for i, u in enumerate(pl.units):
        if (join_line and groups and not u.breath and u.pause_before == 0.0
                and pl.units[groups[-1][-1]].line == u.line
                and picks[groups[-1][-1]][0] == picks[i][0] and picks[groups[-1][-1]][2:] == picks[i][2:]):
            groups[-1].append(i)
        else:
            groups.append([i])

    chunks: List[tuple] = []  # (start_sample, audio)
    cursor = 0.0
    for g in groups:
        i, last = g[0], g[-1]
        u = pl.units[i]
        _, uv, temp, urate = picks[i]
        gtext = " ".join(pl.units[k].text for k in g)
        w = tighten(np.asarray(tts.infer(text=gtext, voice=uv, temperature=temp), dtype=np.float32), sr, pc)
        nat = len(w) / sr
        if timeline is not None:
            tm = timeline[i]
            event = bool(u.events)
            start = tm.start - (tm.gap_before if event else 0.0)
            target = max(timeline[last].end - start, 0.2)
            rate = float(np.clip(nat / target, pc.min_rate, pc.max_rate))
            start = max(start, cursor + (0.15 if i else 0.0))
            prev_end = timeline[i - 1].end if i else 0.0
            breath_at = prev_end + pc.breath_lead
        else:
            rate = float(np.clip(urate, pc.min_rate, pc.max_rate))
            if i == 0:
                gap = 0.0
            elif u.breath:
                gap = max(u.pause_before, pc.breath_lead + pc.breath_duration + pc.breath_tail)
            else:
                base = (pc.dialogue_gap if u.is_dialogue else pc.paragraph_gap) if u.paragraph_start else pc.sentence_gap
                gap = base + u.pause_before
            start = cursor + gap
            breath_at = cursor + pc.breath_lead
        y = _rms_norm(change_speed(w, rate), pc.target_rms_db)
        if u.breath and i > 0:
            chunks.append((breath_at, synth_breath(sr, pc.breath_duration, pc.breath_level_db)))
        chunks.append((start, y))
        cursor = start + len(y) / sr

    total = int((cursor + pc.tail) * sr)
    canvas = np.zeros(total, dtype=np.float32)
    for s, a in chunks:
        s0 = int(s * sr)
        if s0 + len(a) > len(canvas):
            canvas = np.pad(canvas, (0, s0 + len(a) - len(canvas)))
        canvas[s0:s0 + len(a)] += a
    return NarrationResult(audio=canvas, sample_rate=sr, units=pl.units, removed_tags=pl.removed, variants_used=used)
