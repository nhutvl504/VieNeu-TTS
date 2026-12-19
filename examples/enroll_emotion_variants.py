"""Dang ky bien the giong theo cam xuc tu cac clip tham chieu, de tag [happy]/[sad]/... chon dung giong.

    python examples/enroll_emotion_variants.py "Ten giong" clips_dir/ --out my_voices.json

``clips_dir`` chua cac file ``<trang_thai>.wav`` (happy.wav, sad.wav, whisper.wav, angry.wav, thoughtful.wav, ...),
moi file 3-8 giay, CUNG MOT NGUOI NOI voi giong goc, doc voi dung cam xuc do. Script dang ky chung thanh
``"Ten giong/<trang_thai>"`` va luu vao ``--out``; sau do ``narrate(..., voice="Ten giong")`` tu dung bien the khi gap tag.

LUU Y NGUON CLIP: chi dung ban ghi cua chinh ban, hoac giong ban co su dong y ro rang va giay phep phu hop.
Khong dung audio do dich vu TTS thuong mai tao ra neu dieu khoan cua dich vu cam dung output de phat trien/huan luyen
mo hinh hoac dich vu AI (vd ElevenLabs Prohibited Use Policy, muc 12), va khong clone giong nguoi that khi chua duoc phep.

Van ban goi y de doc cho moi cam xuc (doc thanh tieng that su vui/buon/...):
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf

from vieneu import Vieneu

SUGGESTED = {
    "happy": "Hôm nay mình có một tin vui muốn kể cho các bạn nghe, mọi chuyện đã thay đổi hoàn toàn rồi!",
    "sad": "Bà đã đi rồi. Căn nhà từ nay chỉ còn lại mình ông, và tiếng đồng hồ tích tắc trong đêm.",
    "whisper": "Nhỏ tiếng thôi nhé, đừng để ai nghe thấy bí mật này.",
    "angry": "Ngươi dám sao? Ta nói cho ngươi biết, hôm nay ngươi đừng hòng bước ra khỏi nơi này!",
    "thoughtful": "Lúc đầu mình cũng không chắc lắm, nhưng nghĩ lại thì thấy mọi thứ đều có lý do của nó.",
    "excited": "Trời ơi, thật không? Mình không tin nổi luôn, tuyệt vời quá đi mất!",
    "calm": "Đêm đó, trời mưa rất lớn. Cả ngôi làng chìm trong màn sương dày đặc, và không ai dám bước ra khỏi nhà.",
}
__doc__ += "\n".join(f"  {k:10s} {v}" for k, v in SUGGESTED.items())


def main():
    ap = argparse.ArgumentParser(description="Dang ky bien the giong theo cam xuc")
    ap.add_argument("voice", help="ten giong goc, vd 'Quang Toản' (da co san trong preset)")
    ap.add_argument("clips_dir")
    ap.add_argument("--out", required=True, help="file JSON de luu giong (khong ghi de asset cua goi)")
    ap.add_argument("--denoise", action="store_true", help="khu nhieu ref (mac dinh tat vi ref thuong da sach)")
    a = ap.parse_args()

    tts = Vieneu()
    if a.voice not in {vid for _, vid in tts.list_preset_voices()}:
        sys.exit(f"Khong co giong goc '{a.voice}'.")
    clips = sorted(p for p in Path(a.clips_dir).iterdir() if p.suffix.lower() in (".wav", ".mp3", ".flac"))
    if not clips:
        sys.exit("Khong thay file .wav/.mp3/.flac nao.")
    for c in clips:
        state = c.stem.lower()
        info = sf.info(str(c))
        dur = info.frames / info.samplerate
        if dur < 3.0:
            print(f"BO QUA {c.name}: {dur:.1f}s (can it nhat 3 giay)")
            continue
        if dur > 8.5:
            print(f"LUU Y {c.name}: {dur:.1f}s, VieNeu chi dung 8 giay dau")
        tts.add_voice(f"{a.voice}/{state}", c, denoise=a.denoise, gender=tts.get_preset_voice(a.voice).get("gender", ""),
                      description=f"{a.voice} - {state}")
        print(f"OK {a.voice}/{state} ({dur:.1f}s)")
    tts.save_voices(a.out)
    print("Da luu:", a.out)


if __name__ == "__main__":
    main()
