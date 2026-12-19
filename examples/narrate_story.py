"""Doc truyen co tag kieu ElevenLabs bang VieNeu v3 Turbo.

    python examples/narrate_story.py story.txt out.wav --voice "Quang Toản" --title "Tên truyện"

Tag ho tro (xem src/vieneu_utils/tag_adapter.py):
  su kien   [chuckles] [laughs] [sighs] [clears throat]   -> token that cua VieNeu
  trang thai [happy] [excited] [thoughtful] [sad] [calm]    -> toc do + temperature cho phan sau
  nghi/hit  [inhales deeply] [pauses] [long pause]          -> khoang lang (+ tieng hit tong hop)
Dong bat dau bang "--" la loi thoai. Tag khong biet bi xoa va in canh bao.
"""
import argparse
import json

import soundfile as sf

from vieneu import Vieneu
from vieneu_utils.narration import Timing, narrate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text_file")
    ap.add_argument("out_wav")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--title", default="")
    ap.add_argument("--timeline", default=None,
                    help="JSON [{start,end,gap_before}] cua ban tham chieu, cung so cau (ke ca tieu de)")
    a = ap.parse_args()

    tl = None
    if a.timeline:
        tl = [Timing(r["start"], r["end"], r.get("gap_before", 0.0)) for r in json.load(open(a.timeline, encoding="utf-8"))]
    tts = Vieneu()
    r = narrate(tts, open(a.text_file, encoding="utf-8").read(), a.voice, title=a.title, timeline=tl)
    sf.write(a.out_wav, r.audio, r.sample_rate)
    print(f"{a.out_wav}: {len(r.audio) / r.sample_rate:.1f}s, {len(r.units)} cau")
    if r.removed_tags:
        print("Canh bao - tag khong ho tro da bi xoa:", sorted(set(r.removed_tags)))


if __name__ == "__main__":
    main()
