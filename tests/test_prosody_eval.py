import numpy as np
import pytest

from vieneu_utils import prosody_eval as pe
from vieneu_utils.narration import synth_breath

SR = 48000


def _tone(f, dur=1.0, amp=0.3):
    t = np.arange(int(SR * dur)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_f0_stats_detects_known_pitch():
    s = pe.f0_stats(_tone(150.0), SR)
    assert s["median"] == pytest.approx(150.0, rel=0.03)
    assert s["std_st"] < 0.5


def test_f0_stats_semitone_difference():
    a, b = pe.f0_stats(_tone(120.0), SR)["median"], pe.f0_stats(_tone(240.0), SR)["median"]
    assert 12 * np.log2(b / a) == pytest.approx(12.0, abs=0.5)


def test_speech_rate_and_rms():
    assert pe.speech_rate("abcdefghij", 2.0) == 5.0
    assert pe.rms_dbfs(_tone(200, amp=0.5)) == pytest.approx(20 * np.log10(0.5 / np.sqrt(2)), abs=0.2)


def test_silence_stats_counts_long_pauses():
    w = np.concatenate([_tone(180, 0.6), np.zeros(int(0.5 * SR), np.float32), _tone(180, 0.6)])
    s = pe.silence_stats(w, SR)
    assert s["n_pauses"] == 1 and 0.4 < s["max_pause"] < 0.6


def test_breath_distance_zero_for_identical_and_larger_for_different_shape():
    a = synth_breath(SR)
    assert pe.breath_distance(a, a, SR) == pytest.approx(0.0, abs=1e-6)
    same_shape = synth_breath(SR, seed=99)
    other = (np.random.default_rng(1).standard_normal(len(a)) * 0.01).astype(np.float32)  # nhieu trang, khong tao hinh
    assert pe.breath_distance(same_shape, a, SR) < pe.breath_distance(other, a, SR)


def test_compare_sentences_reports_pitch_shift_in_semitones():
    ref = _tone(120.0, 2.0)
    cand = _tone(240.0, 2.0)
    rows = pe.compare_sentences(cand, SR, ref, SR, [pe.SentenceRef("abcd", 0.2, 1.5)])
    assert rows[0]["d_f0_st"] == pytest.approx(12.0, abs=0.6)
    sc = pe.score(rows)
    assert sc["mean_abs_d_f0_st"] == pytest.approx(12.0, abs=0.6) and sc["n"] == 1
