"""Model co 'nghe' token khong: loss teacher-forced cua hang la het KHI CO token dung vs khi thay token bang token khac/xoa.
Neu loss gan bang nhau -> model bo qua token. Dung: train-venv/bin/python lora_emotion/diag_token.py <model_repo_or_dir>"""
import sys, json
import numpy as np, torch
sys.path.insert(0, "/Users/nhutle/workplace/voice/VieNeu-TTS/finetune")
from vieneu_lora import V3TurboLoraDataset, load_rows
from vieneu_lora.model import compute_loss
from transformers import AutoTokenizer
from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint

repo = sys.argv[1] if len(sys.argv) > 1 else "pnnbao-ump/VieNeu-TTS-v3-Turbo"
dev = torch.device("mps")
tok = AutoTokenizer.from_pretrained(repo, subfolder="update", trust_remote_code=True)
model = load_v3_turbo_checkpoint(repo, subfolder="update", device=dev, dtype=torch.float32).eval()
rows = [r for r in load_rows("/Users/nhutle/workplace/voice/lora_emotion/data/train.parquet")]
out = {}
for st, token in (("shouting", "<|emotion_5|>"), ("happy", "<|emotion_6|>")):
    sel = [r for r in rows if r["state"] == st][:24]
    variants = {"token dung": sel,
                "xoa token": [dict(r, phones=r["phones"].replace(token, "").strip()) for r in sel],
                "token sai (emotion_7)": [dict(r, phones=r["phones"].replace(token, "<|emotion_7|>")) for r in sel]}
    for name, rs in variants.items():
        ds = V3TurboLoraDataset(rs, tok, model.config, max_length=1024)
        losses = []
        with torch.no_grad():
            for k in range(0, len(ds), 4):
                b = ds.collate([ds[j] for j in range(k, min(k + 4, len(ds)))])
                b = {a: v.to(dev) for a, v in b.items()}
                _, m = compute_loss(model, b, 1.0, 8.0)
                losses.append(m["audio_loss"])
        out[(st, name)] = float(np.mean(losses))
        print(f"{st:9s} {name:22s} audio loss {np.mean(losses):.4f}", flush=True)
