import numpy as np
import pytest

from vieneu_utils.narration import Pacing, Timing, narrate, synth_breath, tighten

SR = 48000


class FakeTTS:
    """Tra ve 1 am 180Hz dai theo so ky tu, kem 0.5s im lang hai dau va 0.8s lang giua cau."""
    sample_rate = SR

    def __init__(self):
        self.calls = []

    def get_preset_voice(self, name=None):
        return {"name": name}

    def infer(self, text, voice=None, temperature=0.7, **kw):
        self.calls.append((text, voice, temperature))
        n = int(SR * (0.05 * len(text)))
        t = np.arange(n) / SR
        tone = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        half = len(tone) // 2
        return np.concatenate([np.zeros(SR // 2, np.float32), tone[:half], np.zeros(int(0.8 * SR), np.float32), tone[half:], np.zeros(SR // 2, np.float32)])


def test_tighten_trims_edges_and_caps_inner_silence():
    p = Pacing()
    w = FakeTTS().infer("abcdefghij")
    out = tighten(w, SR, p)
    assert len(out) < len(w) - int(0.9 * SR)          # bo ~1.0s dau/cuoi va rut 0.8s -> 0.34s
    assert abs(out[:int(0.03 * SR)]).max() == 0       # van con pad im lang dau cau


def test_synth_breath_level_and_length():
    b = synth_breath(SR, 0.9, -27.0)
    assert len(b) == int(0.9 * SR)
    assert 20 * np.log10(np.abs(b).max()) == pytest.approx(-27.0, abs=0.5)


def test_narrate_never_speaks_tags_and_returns_audio():
    tts = FakeTTS()
    r = narrate(tts, "-- [happy] Chào bạn nhé.\n-- [chuckles] Vui quá.", voice="Quang Toản", title="Tiêu đề")
    assert r.sample_rate == SR and len(r.audio) > SR
    spoken = " ".join(c[0] for c in tts.calls)
    assert "happy" not in spoken and "chuckles" not in spoken and "[cười]" in spoken
    assert tts.calls[0][1] == {"name": "Quang Toản"}


def test_narrate_state_changes_temperature_and_duration():
    tts = FakeTTS()
    narrate(tts, "[happy] Cùng một câu nói.\nCùng một câu nói.", voice="v")
    assert tts.calls[0][2] == 0.9 and tts.calls[1][2] == 0.7
    a = narrate(FakeTTS(), "[happy] Cùng một câu nói.").audio   # happy -> nhanh hon
    b = narrate(FakeTTS(), "Cùng một câu nói.").audio
    assert len(a) < len(b)


def test_narrate_breath_adds_gap():
    with_breath = narrate(FakeTTS(), "Câu một.\n[inhales deeply] Câu hai.").audio
    without = narrate(FakeTTS(), "Câu một.\nCâu hai.").audio
    assert len(with_breath) > len(without) + int(0.4 * SR)


def test_narrate_timeline_places_sentences_at_reference_starts():
    tts = FakeTTS()
    tl = [Timing(0.0, 1.2), Timing(3.0, 4.2)]
    r = narrate(tts, "Câu một. Câu hai.", voice="v", timeline=tl)
    a = r.audio
    assert abs(len(a) / SR - (4.2 + Pacing().tail)) < 0.6
    first_active = np.where(np.abs(a) > 1e-3)[0]
    assert first_active[0] / SR < 0.2
    # khoang giua 2 cau (1.4s -> 2.9s) phai lang
    assert np.abs(a[int(1.6 * SR): int(2.8 * SR)]).max() < 1e-3


def test_narrate_timeline_length_mismatch_raises():
    with pytest.raises(ValueError):
        narrate(FakeTTS(), "Một. Hai. Ba.", timeline=[Timing(0, 1)])
