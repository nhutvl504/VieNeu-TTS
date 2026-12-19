# Đánh giá thị trường: TTS tiếng Việt chạy local, tương đương VieNeu v4 + cảm xúc kiểu ElevenLabs

Ngày: 2026-12-19. Máy thử: Mac M4 24GB, không NVIDIA. Branch: `eval/market-research`.

Quy ước độ tin cậy:
- **[V]** đã tự kiểm tra (chạy máy, gọi API công khai, đọc code fork, đọc HF/GitHub API).
- **[R]** chỉ đọc từ README/model card, chưa chạy.
- **[?]** không tìm thấy bằng chứng.

Giới hạn của lần thử: tôi không nghe được audio. Mọi nhận xét về "nghe thế nào" đều **chưa kiểm chứng**. Phần đã kiểm chứng chỉ gồm: chạy được, độ dài, thời gian sinh, và ASR (mlx-whisper large-v3-turbo) có đọc lại đúng câu không. Cảm xúc thật sự cần Nhựt nghe các file wav.

---

## 1. Kết luận ngắn

1. **Không có dự án open-source chạy local nào hiện có đủ cả hai: tiếng Việt tốt + cloning ngang v4 + audio tag kiểu ElevenLabs.** Hầu hết model mạnh về cảm xúc (Qwen3-TTS, CosyVoice 3, Chatterbox, MOSS-TTSD, Dia, Orpheus, Zonos, Spark, MegaTTS3) **không hỗ trợ tiếng Việt** trong tài liệu chính thức **[V: đọc README từng repo]**.
2. Ba ứng viên có tiếng Việt thật + có điều khiển cảm xúc:
   - **IndexTTS2 bản tiếng Việt** (`dinhthuan/index-tts-2-vietnamese`, kèm bản MLX `vanch007/mlx-indextts2-vietnamese-*`): chạy được trên M4, ASR đọc lại đúng cả 3 câu **[V]**. Điều khiển cảm xúc bằng vector 8 chiều / audio tham chiếu / mô tả văn bản, **không** có tag inline.
   - **Fish Audio S2-Pro** (4B, có bản MLX 8-bit): có tag inline `[whisper] [excited] [laughing]`, nhiều speaker, vi nằm trong danh sách ngôn ngữ **[V]**. Chạy được trên M4 nhưng ASR cho thấy lỗi từ/dấu rõ hơn, và **license không cho thương mại** **[V]**.
   - **VieNeu v3 Turbo (fork hiện tại)**: nhanh nhất, tiếng Việt ổn định, Apache-2.0, nhưng chỉ có 3 tag cảm xúc **[V]**.
3. **VieNeu v4 không phải hướng "cảm xúc".** API công khai nói `emotion` là trường chỉ của v3 (nay đã ngừng trên cloud), "v4 has no styles and deletes any tag it cannot voice" **[V: https://docs.vieneu.io/llms.txt]**. v4 hiện render 5 tag: `[cười] [thở dài] [hắng giọng] [ừm] [shh]` **[V: https://api.vieneu.io/api/v1/emotion-tags?engine=v4]**. Điểm hơn v3 Turbo là cloning (web-only từ 2026-09-23), dialogue, dub, SRT, streaming 1-2 giây đến audio đầu.
4. **Khuyến nghị:** giữ VieNeu v3 Turbo làm engine mặc định, thêm **lớp adapter tag kiểu ElevenLabs** đứng trên nhiều engine (phần 6). Thêm IndexTTS2-vi làm engine "expressive" cho đoạn cần cảm xúc mạnh. Không finetune VieNeu để học cảm xúc mới ở giai đoạn đầu (thiếu dữ liệu và rủi ro cao).

---

## 2. Đọc fork (VieNeu-TTS @ `e5013a1`, release 3.8.7)

Tất cả mục này **[V]** bằng đọc code.

- Kiến trúc v3 Turbo: backbone 12 layer, hidden 768, text vocab 419, audio vocab 1024, codec MOSS-Audio-Tokenizer-Nano 48 kHz, phonemizer sea-g2p. File `src/vieneu/_v3_turbo_engine/configuration_v3_turbo.py`.
- **Cơ chế emotion tag**: `src/vieneu_utils/phonemize_text.py` (dòng 21-55, `_EMOTION_TAG_TO_K`) đổi `[cười]`/`[chuckle]` → `<|emotion_1|>`, `[thở dài]`/`[sigh]` → `<|emotion_2|>`, `[hắng giọng]`/`[clear throat]` → `<|emotion_3|>`. Tag lạ → `_emotion_tag_token` trả `None` (không có token). Token đi thẳng vào chuỗi phoneme; model sinh tiếng cười/thở thật ở vị trí đó.
- **Config đã chừa sẵn 8 slot emotion (`emotion_0..7`, id 8-15) và 1 style head token (id 16, `style_labels`)** nhưng chỉ 1-3 được dùng. Slot 0, 4, 5, 6, 7 chưa có dữ liệu train công khai. Đây là điểm mở rộng tự nhiên, nhưng cần finetune (xem phần 6).
- README ghi `style` argument là deprecated và bị bỏ qua: phong cách theo giọng tham chiếu.
- `src/vieneu_utils/core_utils.py` (dòng 155-190): chunk chỉ gồm cue được giới hạn 13 frame (~1s); tiếng cười/thở/hắng đo được 5-12 frame (tác giả đo 48 lần). Nghĩa là cue là **sự kiện ngắn**, không phải "giọng vui/buồn" kéo dài.
- Finetune (`finetune/README.md`): LoRA một giọng, rank 16, ~6GB VRAM, cần CUDA để train; mỗi clip 3-15s; nhãn là phoneme + codec codes + speaker embedding 192-d. **Pipeline không có cột nhãn cảm xúc**; muốn dạy tag mới phải sửa `prepare_dataset.py`/`train_lora.py` và thêm dữ liệu có tag.
- Serving: `apps/openai_speech.py`, `src/vieneu/v3_turbo_serve/` (CUDA graph, batch liên tục), Docker profile api-gpu/api-cpu. Có `mode="remote"` gọi API (README dòng 435-439).
- Chạy Mac: README ghi CPU/macOS dùng ONNX Runtime, RTF ≈ 0.5 (README dòng 115). Tôi đo thực tế bên dưới.

### Giới hạn so với v4 và ElevenLabs

| | VieNeu v3 Turbo (fork) | VieNeu v4 (API) | ElevenLabs |
|---|---|---|---|
| Tag cảm xúc | 3 (`cười, thở dài, hắng giọng`), "experimental" | 5 (thêm `ừm`, `shh`); tag khác bị xoá | Tag mở: `[whispers] [laughs] [sighs] [excited] [crying] [sarcastic]`... nhiều giọng-nói/âm thanh môi trường [V: https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices] |
| Style/giọng điệu | Không (bị bỏ qua) | Không | Có, qua tag và voice settings |
| Cloning | 3-8s, tự khử nhiễu | "near-original", clone chỉ qua web Studio | Instant + professional |
| Multi-speaker | Conversation mode (batch cả kịch bản) | `POST /v1/dialogue` | Dialogue mode, tag theo từng speaker |
| Local | Có | Không (proprietary) | Không |

Nguồn: README fork; https://docs.vieneu.io/llms.txt; https://api.vieneu.io/api/v1/emotion-tags?engine=v4.

Lưu ý: ElevenLabs hiện đã có Eleven v4, tài liệu nói v4 theo tag tốt hơn v3 **[V: URL ở bảng]**. Chỉ dùng làm baseline.

---

## 3. Bảng khảo sát ứng viên

Ngày commit/license lấy từ GitHub/HF API ngày 2026-12-19. "Vi" = có bằng chứng hỗ trợ tiếng Việt.

| Dự án | Commit cuối | License (code / weights) | Vi? | Điều khiển cảm xúc | Cloning | Mac | Nguồn |
|---|---|---|---|---|---|---|---|
| VieNeu v3 Turbo | 2026-12-08 | Apache-2.0 | **Có (gốc)** [V chạy] | 3 tag inline | 3-8s | ONNX CPU; **đã chạy [V]** | github.com/pnnbao97/VieNeu-TTS |
| VieNeu v4 | n/a | Proprietary, chỉ API | Có | 5 tag | Web-only | Không local | https://docs.vieneu.io/llms.txt |
| **IndexTTS2 (+vi)** | 2026-09-29 (upstream); HF vi 2025-11-18 | bilibili Model Use License; thương mại cần liên hệ indexspeech@bilibili.com | **Có, fine-tune cộng đồng** (card ghi MOS ~4.3, tự báo cáo) [R]; **chạy được [V]** | Vector 8 cảm xúc, audio tham chiếu cảm xúc, `emo_text` (Qwen); không tag inline | Zero-shot ≤15s | **MLX có sẵn [V chạy]**, PyTorch MPS chậm hơn | github.com/index-tts/index-tts; hf.co/dinhthuan/index-tts-2-vietnamese; hf.co/vanch007/mlx-indextts2-vietnamese-fp16 |
| **Fish Audio S2-Pro (4B)** | 2026-12-07 (repo) | Fish Audio Community License; weights Research License, **thương mại phải xin phép** | Có trong danh sách ngôn ngữ (nhóm "other", vi) [V card]; chất lượng thực: xem phần 4 | Tag tự nhiên `[whisper] [excited] [laughing]`, multi-speaker bằng speaker ID | 10-30s | **MLX 8-bit [V chạy]**, GGUF có | github.com/fishaudio/fish-speech; hf.co/fishaudio/s2-pro |
| Fish Drama 3 | 2026-10-29 (HF) | Research license | Có trong metadata vi [V] | Mạnh hơn S2 (cảm xúc, revision nhiều lượt, infill) | Có | 35B-A3B: quá lớn cho 24GB [R] | hf.co/fishaudio/drama-3 |
| Higgs Audio v3 (4B) | 2026-12-11 | **Research + Non-Commercial** | "100+ ngôn ngữ" [R], chưa kiểm vi | Tag inline | Zero-shot | Khuyến nghị SGLang-Omni (CUDA) [R] | github.com/boson-ai/higgs-audio |
| F5-TTS + vi (hynt, 1000h) | 2026-12-18 (upstream) | Code MIT; **weights vi CC-BY-NC-SA-4.0** | **Có** [V card] | Không có điều khiển cảm xúc, theo giọng ref | 3-10s | PyTorch MPS; có GGUF | hf.co/hynt/F5-TTS-Vietnamese-ViVoice |
| Qwen3-TTS (1.7B/0.6B) | 2026-03-17 | Apache-2.0 | **Không** trong 10 ngôn ngữ chính thức [V]. Có 1 fine-tune vi cộng đồng `ShiniChien/Qwen3-TTS-12Hz-1.7B-Vietnamese` (0 download, chưa kiểm) | Instruct bằng ngôn ngữ tự nhiên (rất mạnh trên giấy) | Có + Voice Design | README không nêu Mac [R] | github.com/QwenLM/Qwen3-TTS |
| CosyVoice 3 | 2026-12-11 | Apache-2.0 | **Không** (9 ngôn ngữ) [V] | Instruct | Có | CUDA là chính [R] | github.com/QwenAudio/CosyVoice |
| Chatterbox Multilingual | 2026-11-04; **retired 08/2026** | MIT | **Không** (23 ngôn ngữ không có vi) [V] | Tag chỉ ở Turbo (English) | Có | MPS | github.com/resemble-ai/chatterbox |
| MOSS-TTSD v1.0 | 2026-12-01 | Apache-2.0 | **Không** (20 ngôn ngữ) [V] | Dialogue dài 60 phút | Có | [?] | github.com/OpenMOSS/MOSS-TTSD |
| Dia / Dia2 | 2025-11 | Apache-2.0 | **Không** (chỉ English) [V] | `(laughs)` v.v., `[S1][S2]` | Có | [?] | github.com/nari-labs/dia |
| Orpheus | 2025-12-05 | Apache-2.0 | Không bản chính thức; vài finetune vi cộng đồng chưa kiểm [V HF search] | Tag `<laugh>` v.v. [R] | Hạn chế | llama.cpp | github.com/canopyai/Orpheus-TTS |
| VibeVoice | 2026-10-08 | MIT | Chính thức EN/ZH, giọng thử nghiệm 9 ngôn ngữ khác, **không có vi** [V] | Hội thoại dài | Hạn chế | [?] | github.com/microsoft/VibeVoice |
| Zonos | 2025-03-05 (bỏ dở) | Apache-2.0 | Không (EN/JA/ZH/FR/DE) [V] | Vector cảm xúc | Có | Yếu | github.com/Zyphra/Zonos |
| Spark-TTS | 2025-04-09 (bỏ dở) | Apache-2.0 | Không (ZH/EN) [V] | Pitch/speed | Có | [?] | github.com/SparkAudio/Spark-TTS |
| MegaTTS3 | 2026-06-15 | Apache-2.0 | Không (ZH/EN) [V] | Không | Có | [?] | github.com/bytedance/MegaTTS3 |
| Kokoro | 2025-08-06 | Apache-2.0 | Không có vi trong README [V: chỉ EN + vài ngôn ngữ qua espeak] | Không | **Không cloning** | Có | github.com/hexgrad/kokoro |
| XTTS-v2 (Coqui fork) / viXTTS | fork idiap 2026-12-17; viXTTS 2025-04 | MPL-2.0 (code); **weights CPML non-commercial** [R] | viXTTS có vi nhưng cũ, ít cập nhật | Không | Có | CPU/MPS chậm | github.com/idiap/coqui-ai-TTS; github.com/thinhlpg/vixtts-demo |
| VietTTS (NTT123) | 2023-08-20 | MIT | Có nhưng cũ | Không | Không | n/a | github.com/NTT123/vietTTS |
| Vi-F5-TTS (danhtran2mind) | 2025-10-03 | MIT (repo) | Có, 5 sao, nhỏ | Không | Có | n/a | github.com/danhtran2mind/Vi-F5-TTS |
| ZipVoice | 2025-12-02 | Apache-2.0 | Repo không nêu vi [?] | Không | Có | n/a | github.com/k2-fsa/ZipVoice |
| ElevenLabs (baseline) | n/a | Cloud, trả phí | Có | Tag mở | Có | Không local | URL ở phần 2 |

Chưa kiểm được: Zipvoice-vi (không tìm thấy repo), VietTTS của "nguyenvulebinh" (404), `thinhlpg/viXTTS-Finetune-tools` (404).

---

## 4. Thử nghiệm trên máy (Mac M4 24GB)

Ba câu cố định, giọng tham chiếu = giọng "Trúc Ly" sinh từ VieNeu v3 Turbo (`ref_vieneu_neutral.wav`) để so cùng một giọng. Seed IndexTTS2 = 1. Thư mục kết quả: `/Users/nhutle/workplace/voice/samples/`.

| Câu | VieNeu v3 Turbo | IndexTTS2-vi (MLX fp16) | Fish S2-Pro (MLX 8-bit) |
|---|---|---|---|
| Vui: "Trời ơi, mình vui quá! Cuối cùng mình cũng làm được rồi!" (thêm `[cười]`, `[excited] [laughing]` khi engine hỗ trợ) | `vieneu_v3turbo_happy.wav` | `indextts2_vi_mlx_happy.wav` (emotion=happy, alpha 0.8) | `fish_s2pro_mlx8_happy.wav` |
| Buồn: "Mình nhớ bà nội lắm. Căn nhà bây giờ trống trải quá." (thêm `[thở dài]`, `[sad] [sighs]`) | `vieneu_v3turbo_sad.wav` | `indextts2_vi_mlx_sad.wav` (emotion=sad) | `fish_s2pro_mlx8_sad.wav` |
| Thì thầm: "Nhỏ tiếng thôi nhé, đừng để ai nghe thấy bí mật này." | `vieneu_v3turbo_whisper.wav` (không có cơ chế thì thầm) | `indextts2_vi_mlx_whisper.wav` (emotion=calm: **không có thì thầm thật**) | `fish_s2pro_mlx8_whisper.wav` (`[whisper]`) |

Kết quả ASR (mlx-whisper large-v3-turbo, `language=vi`), **[V]**:

| File | Sample rate | Độ dài | ASR đọc lại |
|---|---|---|---|
| vieneu happy | 48k | 3.04s | "Trời ơi, mình vui quá. Cuối cùng mình cũng làm được rồi." (đúng) |
| vieneu sad | 48k | 3.44s | "Mình nhớ bà nội lắm. Hời, các nhà bây giờ trúng chạy quá." (**sai nửa sau**) |
| vieneu whisper | 48k | 2.48s | "Nghe tiếng thôi nhé, đừng để ai nghe thấy bí mật này." (sai 1 từ) |
| indextts2 happy | 22.05k | 3.75s | "Trời ơi mình vui quá, cuối cùng mình cũng làm được rồi" (đúng) |
| indextts2 sad | 22.05k | 2.95s | "Mình nhớ bà nội lắm, căn nhà bây giờ trống trải quá" (đúng) |
| indextts2 whisper | 22.05k | 3.69s | "Nhỏ tiếng thôi nhé, đừng để ai nghe thấy bí mật này." (đúng) |
| fish happy | 44.1k | 3.30s | "...vui quá, khuôn cùng mình cũng làm được rồi." (sai 1 từ) |
| fish sad | 44.1k | 3.53s | "Mình như ba nổi lắm. Khăn nhà bây giờ trùng trải quá." (**sai nhiều**) |
| fish whisper | 44.1k | 2.83s | "Nhào tiếng thôi nhé..." (sai 1 từ) |

Cách đọc: ASR chỉ đo độ rõ lời, không đo cảm xúc. Câu "buồn" của VieNeu có `[thở dài]` và ASR chỉ đọc sai ở đoạn ngay sau tiếng thở, đáng nghe lại. Mẫu chỉ 3 câu, một giọng, một seed; không đủ để kết luận thống kê.

Tốc độ đo được **[V]**, chỉ mang tính tham khảo:
- VieNeu v3 Turbo (ONNX/CPU trên M4): RTF 0.18-0.42 (câu đầu 0.42 do khởi động) => real-time. Lệnh: `uv run python ../samples/gen_vieneu.py`.
- IndexTTS2-vi MLX fp16: 21-23s wall-clock cho 3-3.7s audio (đã gồm nạp model, câu đầu 86s do tải/biên dịch lần đầu); peak 4.0-4.3 GiB. Tác giả bản MLX báo RTF ~1.5 fp16, ~0.97 bản 8-bit trên M3 Max (https://huggingface.co/vanch007/mlx-indextts2-vietnamese-fp16, **[R]**). Chưa đạt real-time với fp16.
- Fish S2-Pro MLX 8-bit: 7-11s sinh cho 2.8-3.5s audio (RTF ~2.6-3.4, câu đầu gồm khởi động).

Chưa làm: bản 8-bit của IndexTTS2; ghi âm giọng thật làm tham chiếu; thử `emotion-reference-audio` bằng clip thì thầm thật; so sánh nghe mù. Chỉ mới thử cloning bằng giọng tổng hợp, chưa kiểm cloning fidelity với giọng người thật.

Cài đặt đã tạo (ngoài repo fork): `/Users/nhutle/workplace/voice/mlx-indextts/` (+ model 2GB), `/Users/nhutle/workplace/voice/fish-s2-mlx/` (+ cache HF của model Fish).

---

## 5. Bảng chấm điểm (1-5, đánh giá chủ quan của tôi, dựa trên bằng chứng ở trên)

Điểm có dấu * dựa chủ yếu vào [R] hoặc chưa nghe.

| Ứng viên | Chất lượng Việt | Cloning | Cảm xúc | Dialogue | Latency local | Chạy Mac M4 | License (thương mại) | Độ "gần sẵn" | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| VieNeu v3 Turbo (fork) | 4 | 3* | 2 | 4 | 5 | 5 | 5 | 5 (đã là nền) | 33 |
| VieNeu v4 API | 5* | 5* | 2 (5 tag) | 4 | n/a (cloud) | n/a | 1 (trả phí, không local) | 4 (OpenAI-compatible) | tham chiếu |
| IndexTTS2-vi (MLX) | 4 | 4* | 4 (vector/ref, không tag) | 2 | 2 (fp16) / 3 (8-bit*) | 4 | 2 (xin phép) | 3 (CLI MLX, chưa có API) | 25 |
| Fish S2-Pro | 3 | 4* | 5 (tag mở) | 4 | 2 | 3 | 1 (NC) | 3 (có API server, MLX) | 25 |
| F5-TTS-vi | 4* | 4* | 1 | 1 | 3 | 3 | 1 (weights NC) | 3 | 20 |
| Qwen3-TTS (+vi finetune) | 2* | 4* | 5* | 2 | 3* | 2* | 5 | 2 | 25 nhưng tiếng Việt chưa chứng minh |
| Higgs Audio v3 | ?* | 4* | 5* | 3* | 1 | 1 | 1 (NC) | 2 | không phù hợp |
| Còn lại (Chatterbox, CosyVoice3, MOSS-TTSD, Dia, Orpheus, Zonos, Spark, MegaTTS3, VibeVoice, Kokoro) | 1 (không có vi) | | | | | | | | loại |

Top 3 cho mục tiêu "tiếng Việt + local + cảm xúc": **(1) VieNeu v3 Turbo làm nền, (2) IndexTTS2-vi, (3) Fish S2-Pro** (hai cái sau bị chặn bởi license nếu bán sản phẩm).

---

## 6. Đề xuất kiến trúc

### Mục tiêu
Một lớp tương thích ElevenLabs: người dùng viết `[laughs] [whispers] [sad] ...` và nhận kết quả hợp lý trên engine local.

### Phương án A (khuyến nghị): adapter tag + định tuyến engine, không train

```
text có tag ElevenLabs
  -> TagParser: tách [tag], gán phạm vi (inline sự kiện vs. kéo dài đến tag kế/hết câu)
  -> TagMapper (bảng cấu hình YAML):
       sự kiện:  [laughs]/[chuckle]/[giggles] -> <|emotion_1|>   (VieNeu)
                 [sighs]/[exhales]            -> <|emotion_2|>
                 [clears throat]              -> <|emotion_3|>
       trạng thái kéo dài: [happy]/[sad]/[angry]/[calm]... -> vector 8-d của IndexTTS2
                 [whispers]                   -> không có engine local đủ tốt: xem dưới
       không map được -> xoá + cảnh báo (cùng hành vi như v4)
  -> Router theo câu: không có tag trạng thái -> VieNeu (nhanh, 48kHz)
                      có tag trạng thái -> IndexTTS2-vi (hoặc Fish nếu nội bộ/nghiên cứu)
  -> Trộn: cùng một speaker, ghép wav, chuẩn hoá loudness và sample rate (resample IndexTTS2 22.05k lên 48k)
  -> Phơi ra qua apps/openai_speech.py (đã có OpenAI-compatible)
```

Điểm tựa trong fork: `_EMOTION_TAG_TO_K` là bảng alias nên mở rộng alias chỉ là thêm khoá; `Vieneu(mode="remote")` đã có khái niệm engine từ xa, có thể thêm một backend thứ hai cùng interface.

Cùng giọng giữa hai engine là rủi ro lớn nhất: VieNeu dùng speaker embedding 192-d, IndexTTS2 dùng prompt audio, nên hai engine nghe ra hai giọng khác nhau dù cùng ref. Cách giảm: dùng một clip ref cho cả hai và chấp nhận chênh lệch, hoặc chỉ route theo **cả đoạn/cả speaker** thay vì từng câu.

Công sức ước lượng (1 người, đã quen codebase): parser + mapper + router + API: **3-5 ngày**; chuẩn hoá giọng, kiểm tra nghe: **+2-3 ngày**. Chưa có lựa chọn "thì thầm" đạt chuẩn (xem rủi ro).

### Phương án B: dạy VieNeu thêm tag (LoRA / continued training)
Dùng các slot `emotion_0,4,5,6,7` đã có trong config. Cần:
1. Dữ liệu tiếng Việt có nhãn: tiếng cười dài, thì thầm, khóc, hét... **Không thấy dataset công khai** [?].
2. Sửa `finetune/prepare_dataset.py` để phiên âm giữ tag mới (theo `phonemize_text_with_emotions`) và `train_lora.py` để gán embedding cho token mới (LoRA hiện không train embedding mới nếu không chỉ định).
3. GPU CUDA để train (Mac M4 không đủ cho train thực tế).
Rủi ro cao: token mới chỉ học được khi có đủ ví dụ; tác giả gốc còn gọi 3 tag hiện có là "experimental" và phải thêm cơ chế chặn "babble" cho chúng (`core_utils.py`). Công sức: **3-6 tuần** (thu dữ liệu là phần lớn), cộng chi phí GPU thuê.

### Phương án C: pipeline 2 tầng (sinh rồi biến đổi giọng)
Sinh bằng VieNeu rồi dùng model chuyển đổi style/giọng (voice conversion). Tôi chưa khảo sát công cụ nào cho tiếng Việt, nên không đề xuất nếu chưa thử.

### Lộ trình ngắn nhất
1. Tuần 1: adapter + alias (A), chỉ dùng VieNeu, ánh xạ `[laughs] [sighs] [clears throat]` + thêm 2 tag của v4 (`[ừm]`, `[shh]` chưa có token trong fork, chỉ xoá an toàn). Kết quả dùng được ngay.
2. Tuần 2: thêm backend IndexTTS2-vi (MLX 8-bit) cho tag trạng thái; đo RTF 8-bit trên M4 (chưa đo).
3. Tuần 3: nghe mù 20 câu, quyết định có đầu tư B hay không.

### Rủi ro
- **License**: IndexTTS2 cần xin phép nếu thương mại; Fish và F5-vi weights là phi thương mại. Nếu Nhựt chỉ dùng cá nhân thì không chặn.
- **Thì thầm và khóc**: chưa có engine local nào tôi xác nhận được là làm tốt bằng tiếng Việt. Fish là ứng viên gần nhất nhưng chất lượng lời chưa ổn (ASR lỗi ở cả ba câu).
- **Giọng không đồng nhất giữa các engine** (phía trên).
- **CoreML patch của Nhựt**: tôi không có patch đó trong fork (không thấy trong git log hay mã nguồn), nên chưa kiểm xem adapter có tương thích. Cần Nhựt chỉ nơi patch.
- Các số tốc độ/MOS của bên thứ ba là tự báo cáo, chưa tái lập.

---

## 7. Việc chưa kiểm tra

- Chưa nghe audio; chưa đo cảm xúc khách quan (ví dụ SER, F0/energy).
- Chưa chạy: F5-TTS-vi, Qwen3-TTS vi fine-tune, Higgs v3, Orpheus vi, CosyVoice 3, bản 8-bit IndexTTS2.
- Chưa kiểm chứng license bằng văn bản đầy đủ của IndexTTS2 và Fish (chỉ đọc README/model card).
- Chưa thử NVIDIA GPU (không có máy).
- Không có patch CoreML trong fork để thử.
- VieNeu v4 API chưa gọi thử (cần API key trả phí); thông tin v4 chỉ từ tài liệu và endpoint công khai.

## Nguồn chính

- https://github.com/pnnbao97/VieNeu-TTS
- https://docs.vieneu.io/llms.txt
- https://api.vieneu.io/api/v1/emotion-tags?engine=v4
- https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices
- https://github.com/index-tts/index-tts
- https://huggingface.co/dinhthuan/index-tts-2-vietnamese
- https://huggingface.co/vanch007/mlx-indextts2-vietnamese-fp16
- https://github.com/solar2ain/mlx-indextts
- https://github.com/fishaudio/fish-speech
- https://huggingface.co/fishaudio/s2-pro
- https://huggingface.co/mlx-community/fish-audio-s2-pro-8bit
- https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice
- https://github.com/QwenLM/Qwen3-TTS
- https://github.com/QwenAudio/CosyVoice
- https://github.com/resemble-ai/chatterbox
- https://github.com/OpenMOSS/MOSS-TTSD
- https://github.com/boson-ai/higgs-audio
