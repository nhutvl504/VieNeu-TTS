"""R2.2: doi cam xuc GIUA doan trong MOT lan sinh. 'cau thuong. <|emotion_5|> cau la het.' so voi khong token.
Do F0 nua dau va nua sau (40% dau / 40% cuoi). Dung: train-venv/bin/python lora_emotion/midswitch.py <merged> [mps]"""
import json, os, sys
import numpy as np, soundfile as sf, librosa
from vieneu import Vieneu

M, DEV = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "mps")
S = "/Users/nhutle/workplace/voice/samples/"
qt = json.load(open(S + "shout/voices_shouting.json", encoding="utf-8"))["presets"]["Quang Toản"]
V = {"speaker_emb": np.asarray(qt["speaker_emb"], np.float32), "codes": np.asarray(qt["codes"], np.int64), "gender": "male", "description": ""}
PAIRS = [("Anh ta chậm rãi bước vào căn phòng tối, nhìn quanh một lượt.", "Đứng lại ngay cho tôi! Anh định chạy đi đâu hả?"),
         ("Bên ngoài trời đã tạnh mưa, con hẻm vắng hoe không một bóng người.", "Cháy rồi! Mọi người chạy mau ra ngoài đi!"),
         ("Ông lão đặt chén trà xuống bàn, im lặng một lúc lâu.", "Tôi đã nói bao nhiêu lần rồi, đừng có chạm vào nó!")]
tts = Vieneu(mode="v3turbo", backend="pytorch", device=DEV, backbone_repo=M)
os.makedirs(M + "/eval", exist_ok=True)


def f0(w):
    x = librosa.resample(w, orig_sr=48000, target_sr=16000)
    f, _, _ = librosa.pyin(x, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    f = f[~np.isnan(f)]
    return float(np.median(f)) if len(f) > 10 else np.nan


res = {"khong token": [], "co <|emotion_5|>": []}
for i, (a, b) in enumerate(PAIRS):
    for name, mid in (("khong token", " "), ("co <|emotion_5|>", " <|emotion_5|> ")):
        w = np.asarray(tts.infer(text=a + mid + b, voice=V, temperature=0.7, apply_watermark=False, max_chars=1000), np.float32)
        sf.write(f"{M}/eval/midswitch_{i}_{'tok' if 'emotion' in name else 'none'}.wav", w, 48000)
        n = len(w)
        res[name].append(12 * np.log2(f0(w[int(0.6 * n):]) / f0(w[: int(0.4 * n)])))
for k, v in res.items():
    print(f"{k:18s} nua sau cao hon nua dau TB {np.mean(v):+.1f} bc  (tung doan: {np.round(v, 1).tolist()})")
