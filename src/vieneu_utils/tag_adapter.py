"""Adapter: tag kieu ElevenLabs -> co che that cua VieNeu v3 Turbo.

VieNeu v3 Turbo chi co 3 token su kien that (``[cười]``, ``[thở dài]``, ``[hắng giọng]``). Mot tag la
(``[happy]``) se bi phonemize nhu chu thuong, tuc bi DOC TO. Module nay doi tag ve dang an toan:

* Su kien   (``[chuckles]``, ``[sighs]``, ``[clears throat]``...) -> token that cua VieNeu.
* Trang thai (``[happy]``, ``[thoughtful]``, ``[sad]``...)       -> (toc do, temperature) cho phan van ban sau tag,
  cho den tag trang thai ke tiep hoac het dong.
* Khoang nghi (``[inhales deeply]``, ``[pauses]``...)          -> khoang lang (``pause_before``); ``breath=True``
  neu la tieng hit (de lop audio chen tieng hit tong hop).
* Tag khong biet                                                -> bi xoa va bao trong ``Plan.removed``.

Module khong phu thuoc audio/torch: chi xu ly chuoi.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

EVENT_TAGS: Dict[str, str] = {
    "chuckles": "[cười]", "chuckle": "[cười]", "laughs": "[cười]", "laugh": "[cười]",
    "laughing": "[cười]", "giggles": "[cười]", "giggle": "[cười]",
    "sighs": "[thở dài]", "sigh": "[thở dài]", "exhales": "[thở dài]",
    "clears throat": "[hắng giọng]", "clear throat": "[hắng giọng]",
}
NATIVE_TAGS = ("cười", "thở dài", "hắng giọng")

# (rate, temperature): rate > 1 doc nhanh hon, < 1 cham hon. Do tren ban ElevenLabs: vui nhanh/cao hon, tran tro cham/phang hon.
STATE_TAGS: Dict[str, Tuple[float, float]] = {
    "happy": (1.06, 0.9), "excited": (1.10, 1.0), "cheerful": (1.05, 0.9),
    "thoughtful": (0.93, 0.7), "sad": (0.88, 0.7), "calm": (0.95, 0.65), "serious": (0.95, 0.7),
    "angry": (1.05, 1.1), "whisper": (0.9, 0.6), "whispers": (0.9, 0.6),
}
# Tag ngu dieu: (rate, temperature, pitch_st, gain_db). Do tren 1 ban ElevenLabs v3 (truyen 'Lam', 16 doan, moi tag
# 1 mau - xem samples/tag_segments.py): lech so voi trung vi ca bai. Cao do/do to ap dung sau khi sinh (kep o
# Pacing.max_pitch_shift); muc cuc lon nhu [shouting] +15.7 ban cung chi dat mot phan - can bien the giong that.
PROSODY_TAGS: Dict[str, Tuple[float, float, float, float]] = {
    "slowly": (0.95, 0.7, -1.0, 0.0),
    "tense": (1.00, 0.8, -0.9, 3.1),
    "somber": (0.95, 0.7, -1.0, 0.9),
    "nervously": (0.89, 0.8, 0.0, 2.3),
    "hushed": (0.95, 0.6, 1.5, -2.0),
    "gasps": (0.97, 0.9, 7.6, 4.7),
    "shouting": (1.18, 1.0, 15.7, 4.7),
    "shouts": (1.18, 1.0, 15.7, 4.7),
    "relieved": (0.88, 0.8, 1.0, -2.5),
    "warmly": (1.10, 0.8, 2.0, -1.4),
    "softly": (0.87, 0.6, -2.2, -3.1),
    "voice breaking": (0.96, 0.9, 2.2, -1.5),
    "tenderly": (1.00, 0.7, -1.0, -4.1),
    "laughing": (1.17, 0.9, 4.8, -1.9),   # di kem token [cười] (EVENT_TAGS)
    "whispers": (0.90, 0.6, -2.0, -3.0),
    "whisper": (0.90, 0.6, -2.0, -3.0),
}
PAUSE_TAGS: Dict[str, float] = {
    "inhales deeply": 0.6, "inhales": 0.5, "pauses": 0.7, "long pause": 1.0, "short pause": 0.3, "gasps": 0.5,
}
BREATH_TAGS = frozenset({"inhales deeply", "inhales", "gasps"})
GASP_TAGS = frozenset({"gasps", "gasp"})
DEFAULT_STATE: Tuple[float, float] = (1.0, 0.7)

_TAG_RE = re.compile(r"\[([^\]]+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!:])\s+")
_DIALOGUE_RE = re.compile(r"^\s*(?:--|—|–)\s*")


@dataclass
class Unit:
    """Mot cau da xu ly tag, san sang dua vao ``tts.infer``."""
    text: str
    rate: float = 1.0
    temperature: float = 0.7
    events: List[str] = field(default_factory=list)
    pause_before: float = 0.0
    breath: bool = False
    is_dialogue: bool = False
    paragraph_start: bool = False
    state: Optional[str] = None  # ten tag trang thai dang hieu luc ("happy", ...), dung de chon bien the giong
    line: int = 0                # so thu tu dong/doan nguon (tieu de = -1)
    pitch_st: float = 0.0        # doi cao do sau khi sinh (ban cung)
    gain_db: float = 0.0         # doi do to sau khi sinh (dB)
    breath_kind: str = "inhale"  # "inhale" | "gasp"


@dataclass
class Plan:
    units: List[Unit]
    removed: List[str]


def split_sentences(line: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(line) if s.strip()]


def plan(text: str, default: Tuple[float, float] = DEFAULT_STATE, title: str = "") -> Plan:
    """Tach ``text`` (moi dong la 1 doan; dong bat dau ``--`` la thoai) thanh cac ``Unit`` theo cau.

    ``title`` (neu co) duoc doc nhu cau dau tien (ElevenLabs doc ca tieu de).
    """
    units: List[Unit] = []
    removed: List[str] = []
    if title.strip():
        units.append(Unit(text=title.strip(), rate=default[0], temperature=default[1], paragraph_start=True, line=-1))
    line_no = -1
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        line_no += 1
        is_dialogue = bool(_DIALOGUE_RE.match(line))
        line = _DIALOGUE_RE.sub("", line, count=1)
        rate, temp = default
        pitch, gain = 0.0, 0.0
        state_name: Optional[str] = None
        pending_pause, pending_breath, pending_kind = 0.0, False, "inhale"
        first = True
        for sent in split_sentences(line):
            events: List[str] = []
            out, pos = "", 0

            def flush():
                nonlocal out, events, pending_pause, pending_breath, pending_kind, first
                t = re.sub(r"\s+", " ", out).strip()
                if t:
                    units.append(Unit(text=t, rate=rate, temperature=temp, events=events,
                                      pause_before=pending_pause, breath=pending_breath,
                                      is_dialogue=is_dialogue, paragraph_start=first, state=state_name,
                                      line=line_no, pitch_st=pitch, gain_db=gain, breath_kind=pending_kind))
                    pending_pause, pending_breath, pending_kind, first = 0.0, False, "inhale", False
                    events = []
                out = ""

            for m in _TAG_RE.finditer(sent):
                out += sent[pos:m.start()]
                pos = m.end()
                tag = m.group(1).strip().lower()
                known = False
                if tag in PROSODY_TAGS or tag in STATE_TAGS:
                    if re.sub(r"\[[^\]]*\]", "", out).strip():
                        flush()                      # doi trang thai giua cau -> doan moi
                    if tag in PROSODY_TAGS:
                        rate, temp, pitch, gain = PROSODY_TAGS[tag]
                    else:
                        (rate, temp), pitch, gain = STATE_TAGS[tag], 0.0, 0.0
                    state_name = tag
                    known = True
                if tag in EVENT_TAGS:
                    out += " " + EVENT_TAGS[tag] + " "
                    events.append(tag)
                    known = True
                elif tag in NATIVE_TAGS:
                    out += f" [{tag}] "
                    events.append(tag)
                    known = True
                if tag in PAUSE_TAGS:
                    pending_pause = max(pending_pause, PAUSE_TAGS[tag])
                    if tag in BREATH_TAGS:
                        pending_breath = True
                        pending_kind = "gasp" if tag in GASP_TAGS else pending_kind
                    known = True
                if not known:
                    removed.append(tag)
            out += sent[pos:]
            flush()
    return Plan(units=units, removed=removed)


def clean_text(text: str) -> Tuple[str, List[str]]:
    """Chi doi tag trong chuoi (khong tach cau): dung khi chi can chuoi an toan cho ``tts.infer``."""
    p = plan(text)
    return " ".join(u.text for u in p.units), p.removed
