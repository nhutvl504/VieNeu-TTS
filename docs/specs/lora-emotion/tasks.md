# LoRA cảm xúc cho VieNeu v3 Turbo: Tasks

## Pha 0: Kiểm tra khả thi (1–2 ngày, làm trên Mac được)
- [x] 0.1 Đọc vocab/tokenizer thật: 12 hàng trống (`emotion_0`, `emotion_4..7`, `style_3..9`) + reserved, không cần mở rộng vocab (xem `phase0-findings.md`)
- [x] 0.2 Thử không train: token style đầu prompt (kể cả đã train) không đổi cách đọc quá mức nhiễu; token trống giữa câu chỉ gây nhiễu loạn nhẹ
- [x] 0.3 Chốt: trạng thái và sự kiện đều là token giữa câu trên 12 hàng trống; bắt buộc dữ liệu song song
- [ ] 0.4 Chốt người nói và giấy đồng ý cho việc huấn luyện (R3.2)

## Pha 1: Dữ liệu (1–2 tuần, phần lớn là thu âm)
- [ ] 1.1 Viết kịch bản: 300 câu × (neutral + 4 trạng thái), 200 câu chứa `[thì thầm]`/`[khóc]` (R3.1)
- [ ] 1.2 Thu âm cùng micro/phòng; cắt clip 3–15 giây
- [ ] 1.3 Kiểm lời bằng ASR, loại clip khớp < 90% (`samples/asr_check_file.py`)
- [ ] 1.4 Tạo clip nối đổi trạng thái (15%)
- [ ] 1.5 Tách eval 5%, không trùng câu (R3.3)

## Pha 2: Code + huấn luyện (1–2 tuần, cần GPU CUDA)
- [ ] 2.1 `prepare_dataset.py`: cột `state`, chèn token trạng thái; thêm alias tag mới vào `_EMOTION_TAG_TO_K` (+ test)
- [ ] 2.2 `--unfreeze` bảng embedding text (chỉ cập nhật 12 hàng trống, che gradient các hàng khác); test lưu/merge giữ đúng các hàng
- [ ] 2.3 Chạy thử 1 trạng thái + 1 sự kiện trên tập nhỏ (30 phút) để kiểm pipeline (`acc_cb0` 0,2–0,4)
- [ ] 2.4 Chạy đầy đủ; lưu checkpoint theo eval loss
- [ ] 2.5 Merge model (`merge_lora.py`), đóng gói giọng (`make_voice.py`)

## Pha 3: Đánh giá + tích hợp (3–5 ngày)
- [ ] 3.1 Đo R4.1 (F0 theo cặp), R2.3 (âm sắc), R4.2 (ASR), R4.3 (nghe mù)
- [ ] 3.2 `tag_adapter`/`narration`: dùng token khi model hỗ trợ, gom cả dòng có đổi trạng thái thành 1 lần `infer` (R5.1) + test
- [ ] 3.3 So với cơ chế biến thể hiện tại trên Phần 2; chỉ thay mặc định khi đạt R2.3 và R4.1

## Ước lượng tổng
3–6 tuần, trong đó thu âm là phần dài nhất. Chi phí GPU thuê ngoài phụ thuộc nhà cung cấp; chưa có báo giá.

## Phụ thuộc cần người quyết
- Người nói + giấy đồng ý (0.4)
- GPU: thuê cloud hay máy có sẵn (Pha 2)
