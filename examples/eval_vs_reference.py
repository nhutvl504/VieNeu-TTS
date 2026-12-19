"""So mot ban doc ung vien voi ban tham chieu (vd ElevenLabs) tung cau + tieng hit. Khong can nghe.

    python examples/eval_vs_reference.py cand.wav ref.wav sentences.json [--breath REF_START REF_END CAND_START CAND_END]

``sentences.json``: danh sach {"text", "start", "end"} (giay) tren ban tham chieu. Ban ung vien phai dat cac cau
o cung moc thoi gian (che do ``timeline`` cua ``narrate``). In bang F0/dao dong/toc do tung cau va diem tong hop.
"""
import argparse
import json

import numpy as np
import soundfile as sf

from vieneu_utils import prosody_eval as pe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("ref")
    ap.add_argument("sentences")
    ap.add_argument("--breath", nargs=4, type=float, metavar=("RS", "RE", "CS", "CE"))
    a = ap.parse_args()

    cand, sc = sf.read(a.cand, dtype="float32")
    ref, sr = sf.read(a.ref, dtype="float32")
    sents = [pe.SentenceRef(r["text"], r["start"], r["end"]) for r in json.load(open(a.sentences, encoding="utf-8"))]
    rows = pe.compare_sentences(cand, sc, ref, sr, sents)
    print(f"{'#':>2} {'F0 ref':>7} {'F0 cand':>8} {'dF0(st)':>8} {'rng ref':>8} {'rng cand':>9}  text")
    for r in rows:
        print(f"{r['i']:2d} {r['f0_ref']:7.0f} {r['f0_cand']:8.0f} {r['d_f0_st']:8.1f} {r['range_ref']:8.1f} {r['range_cand']:9.1f}  {r['text'][:40]}")
    s = pe.score(rows)
    print(f"\nDiem (thap = gan tham chieu): |dF0| TB {s['mean_abs_d_f0_st']:.2f} ban cung, |d dao dong| TB {s['mean_abs_d_range_st']:.2f} ban cung ({int(s['n'])} cau)")
    if a.breath:
        rs, re_, cs, ce = a.breath
        d = pe.breath_distance(np.asarray(cand)[int(cs * sc): int(ce * sc)], np.asarray(ref)[int(rs * sr): int(re_ * sr)], sc, sr)
        print(f"Khoang cach tieng hit (dB, 0 = giong het): {d:.2f}")


if __name__ == "__main__":
    main()
