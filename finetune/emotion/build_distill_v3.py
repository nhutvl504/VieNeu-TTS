"""Du lieu lan 3: 4 cam xuc + clip noi doi cam xuc giua doan.
  <|emotion_5|> la het   ref: 'Đột nhiên... Chúc mừng sinh nhật...' (truyen Lam)
  <|emotion_6|> vui manh ref: 2 cau [happy] cua Phan 2 noi lien (~7.5s), tron am sac 0.85 (lan 2 chi 0.5 -> +1.3 bc)
  <|emotion_7|> hot hoang ref: tieng thot + 'Đột nhiên, ánh đèn bật sáng rực rỡ!'
  <|emotion_0|> cuoi khi noi ref: tieng cuoi + 'Nhóm bạn òa lên cười vang...'
Moi hang dung CUNG speaker embedding cua giong goc. Bo hang cam xuc khong dat muc cao do toi thieu (loc mau yeu).
Clip noi: audio neutral cau A + 0.3s + audio cam xuc cau B, phones 'A <|tok|> B' (day doi giua doan).
Chay tu VieNeu-TTS: train-venv/bin/python ../lora_emotion/build_distill_v3.py"""
import glob, json, os, random, sys, time
import numpy as np, soundfile as sf, librosa

sys.path.insert(0, "/Users/nhutle/workplace/voice/VieNeu-TTS/finetune")
from vieneu import Vieneu
from vieneu_utils.narration import _variant_voice
from prepare_dataset import phonemize

R = "/Users/nhutle/workplace/voice/refs/"
S = "/Users/nhutle/workplace/voice/samples/"
OUT = "/Users/nhutle/workplace/voice/lora_emotion/data_v3/"
os.makedirs(OUT + "audio", exist_ok=True)
os.makedirs(OUT + "refs", exist_ok=True)
random.seed(7)
SR = 48000

# --- ref clip ---
ten, srt = sf.read(R + "tension_eleven.wav", dtype="float32")
p2, srp = sf.read(R + "quang_toan_elevenlabs_p2.wav", dtype="float32")
P2 = json.load(open(R + "p2_eleven_sentences.json", encoding="utf-8"))
cut = lambda y, sr, a, b: y[int(a * sr): int(b * sr)]
sf.write(OUT + "refs/gasp.wav", cut(ten, srt, 27.45, 30.45), srt)
sf.write(OUT + "refs/laughing.wav", cut(ten, srt, 32.6, 36.95), srt)
gap = np.zeros(int(0.25 * srp), np.float32)
sf.write(OUT + "refs/happy.wav", np.concatenate([cut(p2, srp, P2[5]["start"] - 0.05, P2[5]["end"] + 0.1), gap,
                                                  cut(p2, srp, P2[11]["start"] - 0.05, P2[11]["end"] + 0.1)]), srp)

# --- cau ---
texts = []
for p in glob.glob(os.path.expanduser("~/Library/Application Support/truyen-reader/scripts/*/ch*.json")):
    if "draft" in p:
        continue
    for l in json.load(open(p, encoding="utf-8")).get("lines", []):
        t = (l.get("text") or "").strip()
        if 40 <= len(t) <= 170 and "[" not in t:
            texts.append(t)
texts = sorted(set(texts))
random.shuffle(texts)
eval_texts = json.load(open("/Users/nhutle/workplace/voice/lora_emotion/data/eval_texts.json", encoding="utf-8"))
train_texts = [t for t in texts if t not in eval_texts][: int(os.environ.get("N_TRAIN", 150))]

tts = Vieneu()
Pv = tts._preset_voices
v = json.load(open(S + "shout/voices_shouting.json", encoding="utf-8"))["presets"]
for k in ("Quang Toản", "Quang Toản/shouting"):
    Pv[k] = dict(v[k], speaker_emb=np.asarray(v[k]["speaker_emb"], np.float32), codes=np.asarray(v[k]["codes"], np.int64))
for st in ("happy", "gasp", "laughing"):
    tts.add_voice(f"Quang Toản/{st}", OUT + f"refs/{st}.wav", denoise=False, gender="male")
base = tts.get_preset_voice("Quang Toản")
base_emb = np.asarray(base["speaker_emb"], np.float32).reshape(-1)
EMO = {  # ten: (token, giong, nguong cao do toi thieu so voi neutral cung cau, bc)
    "shouting": ("<|emotion_5|>", _variant_voice(tts, "Quang Toản/shouting", base, 0.85), 3.0),
    "happy": ("<|emotion_6|>", _variant_voice(tts, "Quang Toản/happy", base, 0.85), 1.5),
    "gasp": ("<|emotion_7|>", _variant_voice(tts, "Quang Toản/gasp", base, 0.85), 2.0),
    "laughing": ("<|emotion_0|>", _variant_voice(tts, "Quang Toản/laughing", base, 0.85), 1.5),
}
eng = tts.engine


def f0(w):
    x = librosa.resample(w, orig_sr=SR, target_sr=16000)
    f, _, _ = librosa.pyin(x, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    f = f[~np.isnan(f)]
    return float(np.median(f)) if len(f) > 10 else np.nan


def row(fn, text, state, phones, w):
    sf.write(OUT + "audio/" + fn, w, SR)
    return dict(file_name=fn, text=text, state=state, phones=phones,
                codes=eng._encode_ref_wav(w, SR).astype(np.int64).tolist(),
                speaker_embedding=base_emb.tolist(), duration=float(len(w) / SR))


recs, kept, dropped, t0 = [], {k: [] for k in EMO}, {k: 0 for k in EMO}, time.perf_counter()
cache = {}
for i, t in enumerate(train_texts):
    ph = phonemize(t)
    wn = np.asarray(tts.infer(text=t, voice=base, temperature=0.7, apply_watermark=False), np.float32)
    if not 3.0 <= len(wn) / SR <= 15.0:
        continue
    fn0 = f0(wn)
    recs.append(row(f"{i:04d}_neutral.wav", t, "neutral", ph, wn))
    cache[i] = (t, ph, wn, {})
    for st, (tok, voice, thr) in EMO.items():
        w = np.asarray(tts.infer(text=t, voice=voice, temperature=0.7, apply_watermark=False), np.float32)
        if not 3.0 <= len(w) / SR <= 15.0:
            continue
        rise = 12 * np.log2(f0(w) / fn0)
        if not rise >= thr:
            dropped[st] += 1
            continue
        kept[st].append(rise)
        recs.append(row(f"{i:04d}_{st}.wav", t, st, f"{tok} {ph}", w))
        cache[i][3][st] = w
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(train_texts)} cau, {len(recs)} hang ({time.perf_counter()-t0:.0f}s)", flush=True)

# --- clip noi: neutral A + cam xuc B (B ngan) ---
ids = [i for i in cache if len(cache[i][0]) <= 110]
random.shuffle(ids)
n_cat = 0
for a, b in zip(ids[0::2], ids[1::2]):
    ta, pa, wa, _ = cache[a]
    tb, pb, _, em = cache[b]
    if not em:
        continue
    st = random.choice(sorted(em))
    w = np.concatenate([wa, np.zeros(int(0.3 * SR), np.float32), em[st]])
    if len(w) / SR > 15.0:
        continue
    recs.append(row(f"cat_{a:04d}_{b:04d}_{st}.wav", ta + " " + tb, "cat_" + st, f"{pa} {EMO[st][0]} {pb}", w))
    n_cat += 1
import pyarrow as pa_, pyarrow.parquet as pq
pq.write_table(pa_.Table.from_pylist(recs), OUT + "train.parquet")
print(f"wrote {OUT}train.parquet: {len(recs)} hang ({n_cat} clip noi), {sum(r['duration'] for r in recs)/60:.1f} phut")
for st in EMO:
    k = kept[st]
    print(f"  {st:9s} giu {len(k)} (bo {dropped[st]} mau yeu), cao hon neutral TB {np.mean(k):+.1f} bc" if k else f"  {st}: 0 hang")
