# Pha 0: Kết quả kiểm tra khả thi (2026-12-19)

Đo trên model `pnnbao-ump/VieNeu-TTS-v3-Turbo` (bản ONNX trong `onnx_update/`, đúng bản SDK dùng), giọng "Thiền Tâm Đức".
Script: `samples/lora_phase0_embed.py`, `lora_phase0_probe.py`, `lora_phase0_noise.py`, `lora_phase0_noref.py`.

## 0.1 Slot token còn trống

`onnx_update/config.json` và `tokenizer.json` (khác `config.json` ở gốc, vốn chỉ khai `emotion_0..4`):

| id | token | Đã train? |
|---|---|---|
| 8 | `emotion_0` | **chưa** |
| 9, 10, 11 | `emotion_1..3` (cười, thở dài, hắng giọng) | rồi |
| 12–15 | `emotion_4..7` | **chưa** |
| 16, 17, 18 | `style_0..2` (tu_nhien, tin_tuc, doc_truyen) | rồi |
| 19–25 | `style_3..9` | **chưa** |
| 26+ | `reserved_*` | **chưa** |

Bằng chứng (`text_emb` trong `vieneu_v3_heads.npz`): mọi hàng chưa train là **cùng một vector** (độ lớn 0,534, cos 1,000 với nhau).
Hàng đã train có độ lớn 1,8–2,2 và cos trung bình 0,226 với nhau.

**Kết luận:** có 12 hàng trống (5 `emotion`, 7 `style`) cộng `reserved`. **Không cần mở rộng vocab.**
Chỉ cần train embedding các hàng này (`--unfreeze` bảng embedding; `tie_word_embeddings = false` nên không dính `text_lm_head`).

## 0.2 Thử không train

Mức nhiễu (cùng cài đặt, sinh 2 lần): x-vector cos 0,960, |lệch F0| 0,58 bán cung (có ref codes);
0,954 và 0,72 (không ref codes).

| Token style đầu prompt | Có ref codes: lệch F0 / cos | Không ref codes: lệch F0 / cos |
|---|---|---|
| `style_1` tin_tuc (đã train) | −0,15 bc / 0,953 | −0,40 bc / 0,950 |
| `style_2` doc_truyen (đã train) | +0,02 bc / 0,964 | −0,33 bc / 0,942 |
| `style_3` (chưa train) | +0,98 bc / 0,908 | −0,58 bc / 0,907 |

- Token style **đã train cũng không đổi được cách đọc**: mọi chênh lệch nằm trong mức nhiễu, kể cả khi bỏ ref codes.
  Khớp với README: "style follows the reference". Speaker embedding và ref codes lấn át token đầu prompt.
- Token chưa train làm lệch giọng hơn nhiễu một chút (cos 0,91). Đó là nhiễu loạn, không phải cảm xúc.
- Token giữa câu: `emotion_0` (chưa train) kéo dài câu thêm 0,13 s, ngang `emotion_1` (cười). `emotion_4` không ổn định (±0,20 s).
  Chưa nghe để biết âm phát ra là gì.
- `ref_drop_rate = 0.45`: lúc train gốc, 45% mẫu bỏ ref codes. Finetune trong repo không dùng ref codes trong ngữ cảnh.

## 0.3 Quyết định thiết kế

1. **Không dựa vào token style đầu prompt** để điều khiển cảm xúc. Đã đo: cơ chế này gần như không tác dụng.
2. **Trạng thái và sự kiện đều là token giữa câu**, đặt ở đầu mỗi đoạn mang trạng thái. Như vậy đổi được giữa đoạn trong một lần sinh (R2.2).
3. Phân bổ 12 hàng trống:
   - `emotion_0` = thì thầm (sự kiện/trạng thái), `emotion_4` = khóc, `emotion_5` = la hét, `emotion_6` = vui, `emotion_7` = buồn
   - `style_3..9` dùng như token giữa câu cho: giận, hào hứng, dịu dàng, căng thẳng, trầm tư, nhẹ nhõm, dự phòng
4. Dữ liệu **song song** (cùng câu, cùng người, đọc neutral và có cảm xúc) là bắt buộc. Lý do: speaker embedding đã lấn át token có sẵn; token mới chỉ học được tác dụng khi nó là biến khác biệt duy nhất giữa hai mẫu.
5. Train embedding các hàng trên cùng LoRA r=16 backbone; thử `--target all` nếu cao độ chưa đạt.

## 0.4 Còn chờ người quyết

- Người nói cho bộ dữ liệu và giấy đồng ý cho việc huấn luyện (R3.2).
- GPU CUDA cho Pha 2.
