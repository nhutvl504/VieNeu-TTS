import numpy as np
import pytest

from vieneu_utils.narration import Pacing, Timing, narrate, synth_breath, tighten

SR = 48000


class FakeTTS:
    """Tra ve 1 am 180Hz dai theo so ky tu, kem 0.5s im lang hai dau va 0.8s lang giua cau."""
    sample_rate = SR

    def __init__(self, presets=()):
        self.calls = []
        self.presets = list(presets)

    def list_preset_voices(self):
        return [(f"desc {p}", p) for p in self.presets]

    def get_preset_voice(self, name=None):
        return {"name": name, "speaker_emb": f"emb-{name}", "codes": f"codes-{name}"}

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
    b = synth_breath(SR, 0.88, -42.4)
    assert len(b) == int(0.88 * SR)
    assert 20 * np.log10(np.sqrt((b ** 2).mean())) == pytest.approx(-42.4, abs=0.3)
    assert np.abs(b[: int(0.005 * SR)]).max() < np.abs(b).max() * 0.2   # tang tu tu, khong bat ngo
    assert np.abs(b[-int(0.01 * SR):]).max() < np.abs(b).max() * 0.05   # tat dan ve 0


def test_narrate_never_speaks_tags_and_returns_audio():
    tts = FakeTTS()
    r = narrate(tts, "-- [happy] Chào bạn nhé.\n-- [chuckles] Vui quá.", voice="Quang Toản", title="Tiêu đề")
    assert r.sample_rate == SR and len(r.audio) > SR
    spoken = " ".join(c[0] for c in tts.calls)
    assert "happy" not in spoken and "chuckles" not in spoken and "[cười]" in spoken
    assert tts.calls[0][1]["name"] == "Quang Toản"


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
    r = narrate(tts, "Câu một. Câu hai.", voice="v", timeline=tl, join_line=False,
                pacing=Pacing(room_tone_db=None, micro_breath_db=None))
    a = r.audio
    assert abs(len(a) / SR - (4.2 + Pacing().tail)) < 0.6
    first_active = np.where(np.abs(a) > 1e-3)[0]
    assert first_active[0] / SR < 0.2
    # khoang giua 2 cau (1.4s -> 2.9s) phai lang
    assert np.abs(a[int(1.6 * SR): int(2.8 * SR)]).max() < 1e-3


def test_narrate_timeline_length_mismatch_raises():
    with pytest.raises(ValueError):
        narrate(FakeTTS(), "Một. Hai. Ba.", timeline=[Timing(0, 1)])


def test_auto_variant_used_for_state_tag_with_neutral_rate_and_temp():
    tts = FakeTTS(presets=["Giong", "Giong/happy"])
    r = narrate(tts, "[happy] Vui quá.\nBình thường.", voice="Giong")
    assert tts.calls[0][1]["codes"] == "codes-Giong/happy"  # cau happy dung ngu dieu bien the
    assert tts.calls[0][2] == 0.7                          # temperature mac dinh, khong phai 0.9
    assert tts.calls[1][1]["name"] == "Giong"
    assert r.variants_used == {0: "Giong/happy"}


def test_explicit_variants_override_and_missing_variant_falls_back():
    tts = FakeTTS(presets=["Giong", "Ref_vui"])
    narrate(tts, "[happy] Vui quá.\n[sad] Buồn quá.", voice="Giong", variants={"happy": "Ref_vui", "sad": "Khong_co"})
    assert tts.calls[0][1]["codes"] == "codes-Ref_vui"
    assert tts.calls[1][1]["name"] == "Giong" and tts.calls[1][2] == 0.7  # sad: roi ve doi toc do/temperature (0.7)


def test_variant_sentence_keeps_natural_pace():
    with_var = narrate(FakeTTS(presets=["G", "G/happy"]), "[happy] Cùng một câu nói.", voice="G").audio
    without = narrate(FakeTTS(presets=["G"]), "[happy] Cùng một câu nói.", voice="G").audio
    assert len(with_var) > len(without)  # khong bi nen nhanh 1.06x khi da co ref mang nhip


def test_auto_variants_can_be_disabled():
    tts = FakeTTS(presets=["G", "G/happy"])
    narrate(tts, "[happy] Vui quá.", voice="G", auto_variants=False)
    assert tts.calls[0][1]["name"] == "G"


def test_variant_keeps_base_timbre_by_default():
    tts = FakeTTS(presets=["G", "G/happy"])
    narrate(tts, "[happy] Vui quá.", voice="G", timbre="base")
    v = tts.calls[0][1]
    assert v["speaker_emb"] == "emb-G" and v["codes"] == "codes-G/happy"   # am sac goc + ngu dieu bien the
    tts2 = FakeTTS(presets=["G", "G/happy"])
    narrate(tts2, "[happy] Vui quá.", voice="G", timbre="variant")
    assert tts2.calls[0][1]["speaker_emb"] == "emb-G/happy"


def test_join_line_synthesizes_same_voice_sentences_together():
    tts = FakeTTS(presets=["G", "G/happy"])
    narrate(tts, "Một câu. Hai câu. [happy] Ba câu. Bốn câu.\nDòng khác.", voice="G")
    assert [c[0] for c in tts.calls] == ["Một câu. Hai câu.", "Ba câu. Bốn câu.", "Dòng khác."]
    tts2 = FakeTTS()
    narrate(tts2, "Một câu. Hai câu.", voice="G", join_line=False)
    assert len(tts2.calls) == 2


def test_join_line_breaks_on_breath_or_pause():
    tts = FakeTTS()
    narrate(tts, "Một câu. [inhales deeply] Hai câu.", voice="G")
    assert len(tts.calls) == 2


def test_timbre_blend_mixes_embeddings_and_validates():
    class EmbTTS(FakeTTS):
        def get_preset_voice(self, name=None):
            e = np.array([1.0, 0.0], np.float32) if name == "G" else np.array([0.0, 1.0], np.float32)
            return {"name": name, "speaker_emb": e, "codes": f"codes-{name}"}
    tts = EmbTTS(presets=["G", "G/happy"])
    narrate(tts, "[happy] Vui quá.", voice="G", timbre=0.5)
    e = tts.calls[0][1]["speaker_emb"]
    assert e[0] == pytest.approx(e[1]) and np.linalg.norm(e) == pytest.approx(1.0, rel=1e-5)
    with pytest.raises(ValueError):
        narrate(EmbTTS(presets=["G"]), "Câu.", voice="G", timbre=2)


def test_tighten_keeps_natural_tail_with_fade():
    p = Pacing()
    t = np.arange(int(0.5 * SR)) / SR
    tone = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    decay = (0.3 * np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.08)).astype(np.float32)  # duoi tat dan
    w = np.concatenate([np.zeros(SR // 2, np.float32), tone, decay, np.zeros(SR, np.float32)])
    out = tighten(w, SR, p)
    tail = out[-int(p.tail_keep * SR):]
    assert np.abs(tail[: int(0.05 * SR)]).max() > 1e-3       # duoi tat dan van tiep tuc, khong ve 0 dot ngot
    assert np.abs(out[-int(0.01 * SR):]).max() < 1e-3        # fade het o cuoi


def test_room_tone_fills_gaps_without_digital_silence():
    r = narrate(FakeTTS(), "Câu một.\nCâu hai.", voice="v")
    a = r.audio
    hop = int(0.01 * SR)
    fr = a[: len(a) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-12)
    assert (db < -100).mean() == 0.0
    assert -80 < np.median(db[db < -60]) < -64


def test_room_reverb_extends_tail_only_when_enabled():
    from vieneu_utils.narration import room_reverb
    x = np.zeros(SR, np.float32); x[1000] = 1.0
    y = room_reverb(x, SR, -20.0, 0.35)
    assert y[1000] == pytest.approx(1.0) and np.abs(y[1000 + int(0.05 * SR):]).max() > 1e-4
    a = narrate(FakeTTS(), "Câu.", voice="v").audio
    b = narrate(FakeTTS(), "Câu.", voice="v", pacing=Pacing(room_reverb_db=-22.0)).audio
    assert len(b) > len(a)



def test_prosody_tag_changes_level_and_pitch_shift_is_capped(monkeypatch):
    import vieneu_utils.narration as nar
    seen = []
    monkeypatch.setattr(nar, "shift_pitch", lambda y, sr, st: (seen.append(st), y)[1])
    loud = narrate(FakeTTS(), "[shouting] Chúc mừng!", voice="v", pacing=Pacing(room_tone_db=None, micro_breath_db=None)).audio
    soft = narrate(FakeTTS(), "[tenderly] Chúc mừng!", voice="v", pacing=Pacing(room_tone_db=None, micro_breath_db=None)).audio
    assert np.sqrt((loud ** 2).mean()) > np.sqrt((soft ** 2).mean())
    assert seen[0] == 3.0                       # +15.7 bi kep ve max_pitch_shift



def test_shouting_variant_uses_full_variant_timbre_by_default():
    class EmbTTS(FakeTTS):
        def get_preset_voice(self, name=None):
            e = np.array([1.0, 0.0], np.float32) if name == "G" else np.array([0.0, 1.0], np.float32)
            return {"name": name, "speaker_emb": e, "codes": f"codes-{name}"}
    tts = EmbTTS(presets=["G", "G/shouting", "G/happy"])
    narrate(tts, "[shouting] Đứng lại!\n[happy] Vui quá.", voice="G")
    e0 = tts.calls[0][1]["speaker_emb"]
    assert e0[1] > e0[0] * 5                                             # la het: nghieng manh ve bien the (0.85)
    e = tts.calls[1][1]["speaker_emb"]
    assert e[0] == pytest.approx(e[1])                                   # happy: tron 0.5 nhu mac dinh
    tts2 = EmbTTS(presets=["G", "G/shouting"])
    narrate(tts2, "[shouting] Đứng lại!", voice="G", timbre_overrides={})
    e2 = tts2.calls[0][1]["speaker_emb"]
    assert e2[0] == pytest.approx(e2[1])
