"""Danh gia lan 3 tren cau DE RIENG: 4 token cam xuc (cao do, do to, giu giong goc) + doi cam xuc GIUA doan.
Dung: train-venv/bin/python lora_emotion/eval_v3.py <merged_dir> [mps]"""
import json, os, sys, tempfile
import numpy as np, soundfile as sf, librosa
from vieneu import Vieneu

M, DEV = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "mps")
OUT = M + "/eval_v3/"
os.makedirs(OUT, exist_ok=True)
TOK = {"shouting": "<|emotion_5|>", "happy": "<|emotion_6|>", "gasp": "<|emotion_7|>", "laughing": "<|emotion_0|>"}
TEXTS = json.load(open("/Users/nhutle/workplace/voice/lora_emotion/data/eval_texts.json", encoding="utf-8"))[:int(os.environ.get("N_EVAL", 6))]
S = "/Users/nhutle/workplace/voice/samples/"
qt = json.load(open(S + "shout/voices_shouting.json", encoding="utf-8"))["presets"]["Quang Toản"]
V = {"speaker_emb": np.asarray(qt["speaker_emb"], np.float32), "codes": np.asarray(qt["codes"], np.int64), "gender": "male", "description": ""}
SR = 48000
tts = Vieneu(mode="v3turbo", backend="pytorch", device=DEV, backbone_repo=M)
xenc = Vieneu(mode="v3turbo", backend="onnx")


def f0(w):
    x = librosa.resample(w, orig_sr=SR, target_sr=16000)
    f, _, _ = librosa.pyin(x, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    f = f[~np.isnan(f)]
    return float(np.median(f)) if len(f) > 10 else np.nan


def loud(w):
    hop = 480; n = len(w) // hop
    db = 20 * np.log10(np.sqrt((w[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    a = db[db > db.max() - 35]
    return float(10 * np.log10(np.mean(10 ** (a / 10))))


def xv(w):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        sf.write(fh.name, w, SR)
        e, _ = xenc.engine.prepare_reference(fh.name, denoise=False, use_ref_codes=False)
    os.unlink(fh.name)
    e = np.asarray(e, np.float32).reshape(-1)
    return e / np.linalg.norm(e)


gen = lambda text: np.asarray(tts.infer(text=text, voice=V, temperature=0.7, apply_watermark=False, max_chars=1000), np.float32)
res = {k: [] for k in TOK}
for i, t in enumerate(TEXTS):
    wn = gen(t)
    sf.write(f"{OUT}{i}_neutral.wav", wn, SR)
    fn, ln, xn = f0(wn), loud(wn), xv(wn)
    for st, tok in TOK.items():
        w = gen(f"{tok} {t}")
        sf.write(f"{OUT}{i}_{st}.wav", w, SR)
        res[st].append((12 * np.log2(f0(w) / fn), loud(w) - ln, float(xv(w) @ xn)))
    print(f"  cau {i} xong", flush=True)
print("\n(1) cau de rieng, so voi cung cau doc binh thuong:")
for st, v in res.items():
    a = np.array(v)
    print(f"  {st:9s} cao do {np.nanmean(a[:,0]):+5.1f} bc | do to {a[:,1].mean():+5.1f} dB | giu giong goc cos {a[:,2].mean():.3f}")

PAIRS = [("Anh ta chậm rãi bước vào căn phòng tối, nhìn quanh một lượt.", "Đứng lại ngay cho tôi! Anh định chạy đi đâu hả?"),
         ("Bên ngoài trời đã tạnh mưa, con hẻm vắng hoe không một bóng người.", "Trời ơi, thật không? Mình vui quá đi mất!"),
         ("Ông lão đặt chén trà xuống bàn, im lặng một lúc lâu.", "Tôi đã nói bao nhiêu lần rồi, đừng có chạm vào nó!")]
print("\n(2) doi cam xuc giua doan trong 1 lan sinh (nua sau so nua dau):")
for st in ("shouting", "happy"):
    d_tok, d_none = [], []
    for i, (a, b) in enumerate(PAIRS):
        for lab, mid, acc in (("none", " ", d_none), ("tok", f" {TOK[st]} ", d_tok)):
            w = gen(a + mid + b)
            sf.write(f"{OUT}mid_{st}_{i}_{lab}.wav", w, SR)
            n = len(w)
            acc.append(12 * np.log2(f0(w[int(0.6 * n):]) / f0(w[: int(0.4 * n)])))
    print(f"  {st:9s} khong token {np.mean(d_none):+5.1f} bc | co token {np.mean(d_tok):+5.1f} bc  (tung doan co token: {np.round(d_tok,1).tolist()})")
