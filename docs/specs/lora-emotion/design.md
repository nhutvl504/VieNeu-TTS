# LoRA cảm xúc cho VieNeu v3 Turbo: Design

## Tổng quan

Dạy model hai loại token trong chuỗi phoneme, dùng lại slot cảm xúc có sẵn trong vocab:

| Loại | Vị trí trong chuỗi | Ví dụ | Slot |
|---|---|---|---|
| Sự kiện | tại chỗ xảy ra | `... <|emotion_4|> ...` = thì thầm/khóc | `emotion_0`, `emotion_4` (+ slot thêm nếu mở rộng vocab) |
| Trạng thái | đầu đoạn, có hiệu lực tới token trạng thái kế tiếp | `<|state_happy|> câu A. <|state_sad|> câu B.` | token mới thêm vào vocab |

**Đã trả lời ở Pha 0** (`phase0-findings.md`): 12 hàng trống (`emotion_0`, `emotion_4..7`, `style_3..9`), không cần mở rộng vocab.
Token style đầu prompt đo được gần như không tác dụng, nên trạng thái cũng là **token giữa câu** đặt đầu mỗi đoạn, không phải token đầu prompt.

## Dữ liệu

```
finetune/dataset_emotion/
  metadata.csv        file_name|text|state      (state: neutral|happy|sad|angry|whisper; text có thể chứa [thì thầm]/[khóc])
  raw_audio/
```

- Thu âm: cùng một người, cùng micro/phòng. Mỗi kịch bản đọc 2 lần: neutral và trạng thái đích (cặp song song giúp model học chênh lệch thay vì học nội dung).
- Clip đổi trạng thái giữa chừng (khoảng 15% dữ liệu): nối 2 clip cùng phiên thu, chèn token trạng thái tại chỗ nối. Đây là dữ liệu dạy R2.2 (đổi trong một lần sinh).
- Gắn nhãn sự kiện: tiếng khóc/thì thầm phải nằm đúng vị trí tag trong `text`; kiểm bằng ASR + mốc từ (`samples/align_sentences.py`).

## Thay đổi code

1. `finetune/prepare_dataset.py`: đọc cột `state`, chèn token trạng thái vào đầu `phones`; giữ tag sự kiện (đã có `phonemize_text_with_emotions`). Thêm ánh xạ tag mới vào `_EMOTION_TAG_TO_K` trong `src/vieneu_utils/phonemize_text.py`.
2. Vocab: nếu cần token mới, thêm vào tokenizer + `resize_token_embeddings`; vì `text_lm_head` và `semantic_backbone.embed_tokens` gắn chung (`_TIED` trong `vieneu_lora/lora.py`), train qua `--unfreeze semantic_backbone.embed_tokens` và kiểm `extra_trainable.safetensors` lưu đúng hàng mới.
3. `train_lora.py`: giữ mặc định LoRA r=16 trên backbone; thử `--target all` nếu cao độ trạng thái chưa đạt (acoustic decoder quyết định chất giọng).
4. `tag_adapter.py`: bảng `STATE_TAGS` trỏ sang token khi model có khả năng (`model_caps`), ngược lại dùng biến thể giọng như hiện tại.
5. `narration.py`: khi model hỗ trợ trạng thái, gom cả dòng (kể cả đổi trạng thái) thành một lần `infer`.

## Huấn luyện

- Phần cứng: GPU CUDA >= 12 GB (README: ~6 GB với cấu hình mặc định; cần thêm khi unfreeze embedding và tăng `max-length` cho clip nối). Mac M4 không train được vì pipeline cần CUDA.
- Lộ trình thử: 3 epoch, lr 2e-4, theo dõi `acc_cb0` (0,2–0,4 từ đầu) và eval loss; dừng khi eval loss ngừng giảm.
- Ước lượng thời gian GPU: 1–3 giờ mỗi lần chạy với 2–3 giờ dữ liệu (chưa đo, xác nhận ở Pha 2).

## Đánh giá

Dùng lại `vieneu_utils.prosody_eval` và các script trong `samples/`:
- `f0_stats` theo cặp neutral/trạng thái cùng câu (R4.1).
- `consistency_report.py` cho độ nhảy âm sắc (R2.3).
- `asr_check_file.py` cho khớp lời (R4.2).
- A/B nghe mù 20 câu (R4.3).

## Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| Không đủ dữ liệu cảm xúc tiếng Việt có quyền | Tự thu âm theo kịch bản trong `examples/enroll_emotion_variants.py`; bắt đầu với 2 trạng thái |
| Model quên sự kiện cũ / đọc sai hơn | Trộn 30% dữ liệu neutral, eval R4.2 mỗi checkpoint |
| Token trạng thái chỉ ảnh hưởng câu đầu | Dữ liệu clip nối (15%) + eval riêng câu thứ 2 sau token |
| Không chạy được trên Mac sau fine-tune | Hạng mục export ONNX riêng; tạm chạy server GPU qua OpenAI-compatible API |
| Vi phạm điều khoản nếu dùng output TTS thương mại | R3.2: chỉ dữ liệu có quyền |
