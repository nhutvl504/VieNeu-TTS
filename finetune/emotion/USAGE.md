# Hướng dẫn dùng các token cảm xúc (LoRA lần 3)

Tài liệu này chỉ nói về **cách dùng**. Cách train và kết quả nằm trong [README.md](README.md).

## 1. Có những token nào

| Token | Cảm xúc | Tag ElevenLabs tương ứng | Cao độ tăng đo được* | Giữ giọng gốc** | Ghi chú |
|---|---|---|---|---|---|
| `<\|emotion_5\|>` | La hét | `[shouting]` | +6,8 bán cung | 0,73 | Mạnh nhất, nhưng nghe lệch giọng gốc nhiều nhất |
| `<\|emotion_6\|>` | Vui | `[happy]` | +2,0 | 0,84 | Nhẹ, giữ giọng tốt nhất |
| `<\|emotion_7\|>` | Hốt hoảng | `[gasps]` | +2,4 | 0,77 | Yếu, mới đạt khoảng một nửa mức của mẫu dạy |
| `<\|emotion_0\|>` | Cười khi nói | `[laughing]` | +3,8 | 0,77 | Vừa cười vừa nói, khác `[cười]` (chỉ chèn tiếng cười) |

\* Trung bình trên 6 câu không dùng khi train, so với chính câu đó đọc bình thường, một lần chạy mỗi câu.
\*\* Độ giống giọng (x-vector cos) giữa câu có token và câu bình thường. 1,0 là giống hệt.

Ba token có sẵn từ model gốc vẫn dùng như cũ, đặt **giữa câu**: `[cười]` (`emotion_1`), `[thở dài]` (`emotion_2`),
`[hắng giọng]` (`emotion_3`).

**Đừng dùng** `emotion_4`, `style_3` đến `style_9`: các slot này chưa train, chỉ làm giọng nhiễu nhẹ
(độ giống giọng còn khoảng 0,91), không tạo ra cảm xúc.

## 2. Điều kiện chạy

- Model đã merge sau khi train (thư mục `.../merged`). Repo không kèm trọng số; xem README để tự train.
- Backend **PyTorch** (`device="mps"` trên Mac, `"cuda"` trên GPU NVIDIA). Chưa chạy được bằng ONNX/CPU.

## 3. Cách dùng

Đặt token ở **đầu câu**, một token cho mỗi câu, sinh **từng câu một**.

```python
import numpy as np, soundfile as sf
from vieneu import Vieneu

MERGED = "/đường/dẫn/tới/merged"
tts = Vieneu(mode="v3turbo", backend="pytorch", device="mps", backbone_repo=MERGED)
voice = tts.get_preset_voice("Thiền Tâm Đức")   # hoặc giọng bạn đã đăng ký

story = [
    ("",              "Chiều thứ bảy, cả xóm nhỏ yên ắng lạ thường."),
    ("<|emotion_7|>", "Ôi, bố về rồi! Sao hôm nay bố về sớm thế?"),
    ("<|emotion_6|>", "Bố cười, giơ lên một chiếc hộp nhỏ buộc nơ đỏ."),
    ("<|emotion_5|>", "Mèo ơi! Xuống ngay! Đừng có nghịch nữa!"),
]
SR, parts = 48000, []
for tok, text in story:
    w = tts.infer(text=(tok + " " + text).strip(), voice=voice, temperature=0.7)
    parts += [w, np.zeros(int(0.5 * SR), np.float32)]      # nghỉ 0,5 giây giữa các câu
sf.write("story.wav", np.concatenate(parts), SR)
```

Quy tắc nên theo:

1. **Một token đầu câu, mỗi câu sinh riêng.** Token ở giữa đoạn chỉ có tác dụng một phần (xem mục 5).
2. **`temperature=0.7`.** Mức này đã dùng khi đo. Cao hơn làm giọng nhiễu hơn.
3. **Câu có token nên ngắn và đủ nghĩa** (khoảng 30 đến 170 ký tự, giống dữ liệu train).
4. Nối các câu bằng khoảng nghỉ 0,45 đến 0,55 giây. Nên thêm nền phòng nhẹ nếu muốn nghe liền
   (xem `narrate()` trong `src/vieneu_utils/narration.py`).
5. Thử vài lần sinh rồi chọn bản tốt nhất; mỗi lần sinh có tính ngẫu nhiên.

## 4. Dùng với giọng nào

LoRA này dạy bằng **một giọng nam**. Với giọng khác, hiệu quả giảm rõ. Đo trên 3 câu, so với câu bình thường:

| Giọng | La hét | Vui | Hốt hoảng | Cười khi nói |
|---|---|---|---|---|
| Giọng dùng để train (nam) | +6,8 | +2,0 | +2,4 | +3,8 |
| Thiền Tâm Đức (nam, preset) | +4,6 | +0,2 | −0,2 | 0,0 |
| Mai Anh (nữ, preset) | +0,2 | +0,4 | −0,5 | +1,2 |

Kết luận: chỉ La hét còn dùng được trên giọng nam khác. Muốn dùng đủ cảm xúc cho giọng khác phải train lại
bằng dữ liệu của chính giọng đó (một LoRA cho một giọng).

## 5. Giới hạn đã biết

- **Độ to không đổi.** Dữ liệu train đã chuẩn hoá âm lượng, nên `<|emotion_5|>` không to hơn câu thường.
  Nếu cần, tăng âm lượng sau khi sinh (khoảng +4 dB cho la hét).
- **Đổi cảm xúc giữa đoạn trong một lần sinh chưa ổn định.** Token la hét đặt ở giữa đoạn làm nửa sau cao hơn
  +1,5 bán cung (không token: −1,0), nhưng chỉ đúng ở 2 trên 3 đoạn thử. Token vui giữa đoạn gần như vô tác dụng.
- **La hét lệch giọng gốc** (độ giống 0,73). Nếu thấy nghe như người khác, đọc câu đó bằng giọng thường.
- **Hốt hoảng yếu.** Có thể chèn thêm tiếng thở hốt hoảng trước câu cho đủ hiệu ứng.
- Các con số mới đo trên 6 đến 8 câu, mỗi câu một lần. Coi là dấu hiệu, chưa phải độ chính xác thống kê.

## 6. Ánh xạ từ tag kiểu ElevenLabs

Hiện **chưa** nối vào `tag_adapter`/`narrate()`: hai chỗ đó vẫn dùng biến thể giọng và đổi tốc độ. Muốn dùng token
mới, tự ánh xạ trước khi gọi `infer`:

```python
TAG_TO_TOKEN = {"shouting": "<|emotion_5|>", "happy": "<|emotion_6|>",
                "gasps": "<|emotion_7|>", "laughing": "<|emotion_0|>"}
```

Các tag khác (`[whispers]`, `[sad]`, `[softly]`...) chưa có token; hãy bỏ tag đó hoặc dùng cách cũ trong `narrate()`.

## 7. Kiểm tra lại sau khi tự train

```bash
python finetune/emotion/diag_token.py <merged>   # loss khi có token đúng / xoá token / token sai
python finetune/emotion/eval_v3.py <merged> mps  # cao độ, độ to, độ giống giọng của 4 token
python finetune/emotion/midswitch.py <merged>    # đổi cảm xúc giữa đoạn
```

`diag_token.py` cho biết model có thực sự dùng token không. Lần train đầu (6 epoch, chỉ LoRA backbone), loss khi có
token và khi xoá token chỉ chênh 0,016, tức token bị bỏ qua. Sau khi đổi cấu hình, chênh lệch tăng lên 0,14.
