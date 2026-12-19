# LoRA cảm xúc cho VieNeu v3 Turbo: Requirements

## Bối cảnh

`vieneu_utils.narration` hiện tạo cảm xúc bằng cách đổi giọng tham chiếu theo từng câu (biến thể `"<giọng>/<trạng thái>"`).
Cách này dùng được, nhưng có hai giới hạn đo được trên Phần 2 "Quán trà đá của ông Bảy":

- Câu đổi trạng thái phải sinh riêng, nên ngữ điệu bắt đầu lại ở mỗi lần đổi.
- Giữ âm sắc gốc (`timbre="base"`) làm mất cao độ cảm xúc (lệch F0 dòng 1,94 bán cung so với 1,26 khi dùng âm sắc biến thể).

Model đã có chỗ cho việc này: `config.json` của `pnnbao-ump/VieNeu-TTS-v3-Turbo` khai báo `emotion_0_token_id`..`emotion_4_token_id`
(id 8-12), trong đó chỉ `emotion_1..3` (cười, thở dài, hắng giọng) đã được huấn luyện. `finetune/prepare_dataset.py` đã giữ token
cảm xúc khi phiên âm (`phonemize_text_with_emotions`), và `finetune/train_lora.py` có `--unfreeze` để train thêm module ngoài LoRA.

## Mục tiêu

Một lần gọi `infer` sinh được cả đoạn có đổi trạng thái giữa chừng, cùng một âm sắc, với tag kiểu ElevenLabs.

## Yêu cầu

### R1. Tag sự kiện mới (inline)
- R1.1 Thêm ít nhất 2 sự kiện vào slot chưa dùng: `[thì thầm]`/`[whispers]` và `[khóc]`/`[sobs]` (ứng viên thêm: `[hét]`, `[cười lớn]`).
- R1.2 Token đặt giữa câu tạo ra âm thanh đúng loại tại đúng vị trí, không đọc to tên tag.
- R1.3 Ba sự kiện đã có (`emotion_1..3`) không suy giảm (xem R4.2).

### R2. Tag trạng thái (điều kiện cả đoạn)
- R2.1 Tối thiểu 4 trạng thái: `happy`, `sad`, `angry`, `whisper` (mở rộng: `excited`, `thoughtful`, `calm`).
- R2.2 Token trạng thái đặt trước một đoạn làm thay đổi cao độ/tốc độ/năng lượng của đoạn đó cho tới token tiếp theo, trong cùng một lần sinh.
- R2.3 Âm sắc giữ nguyên qua các lần đổi trạng thái: độ nhảy x-vector giữa câu liền kề <= 0,23 (mốc ElevenLabs 0,225).

### R3. Dữ liệu
- R3.1 Mỗi trạng thái tối thiểu 20 phút, mỗi sự kiện tối thiểu 200 lần xuất hiện, từ cùng một người nói (một LoRA = một giọng).
- R3.2 Chỉ dùng dữ liệu có quyền: bản thu của chính chủ hoặc người nói đã ký đồng ý cho việc huấn luyện. Không dùng output của dịch vụ TTS thương mại mà điều khoản cấm dùng để huấn luyện mô hình (ElevenLabs Prohibited Use Policy, mục 12).
- R3.3 Có bộ eval tách riêng (khoảng 5%), không trùng câu với train.

### R4. Đánh giá (tự động, dùng `vieneu_utils.prosody_eval`)
- R4.1 Cao độ trạng thái so với bản neutral cùng câu: happy/excited cao hơn >= +2 bán cung, sad thấp hơn >= -1,5 bán cung, whisper có tỉ lệ khung vô thanh >= 60%.
- R4.2 Không suy giảm: khớp lời ASR (whisper-large-v3-turbo) không giảm quá 1 điểm phần trăm so với model gốc; sự kiện cũ vẫn được nhận diện.
- R4.3 Bộ phân loại cảm xúc hoặc người nghe mù đúng >= 70% trên eval set (A/B 20 câu).

### R5. Tích hợp
- R5.1 `tag_adapter` ánh xạ tag ElevenLabs sang token mới khi model hỗ trợ; quay về cơ chế biến thể giọng khi không hỗ trợ.
- R5.2 Model merge dùng được với `Vieneu(mode="v3turbo")` trên GPU. Ghi rõ giới hạn: đường CPU/ONNX chưa nhận model fine-tune (theo `finetune/README.md`), nên chạy trên Mac cần export lại ONNX (hạng mục riêng).

## Ngoài phạm vi
- Đa người nói trong một LoRA.
- Export ONNX/CoreML của model fine-tune (theo dõi riêng).
