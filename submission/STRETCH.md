# Hai thí nghiệm mở rộng · Day 27

Cả hai thí nghiệm dùng dữ liệu của 2A202603392, chia theo cảnh, giữ tổng trọng số 684, dùng seed 12 cho Targeted DR và áp dụng cùng quy tắc chọn α với CP5.

## ST1 · Chọn ngưỡng kiểm chứng nhãn

[Chương trình quét ngưỡng](../stretch/tune_trust.py) thử 289 cặp IoU và điểm xác minh từ 0,10 đến 0,90 với bước 0,05. Trong các cặp đạt Precision tối thiểu 98% trên tập kiểm tay, ưu tiên số mẫu kiểm tay giữ được, sau đó Precision, số mẫu giữ trên toàn kho và cuối cùng ngưỡng cao hơn. Không dùng Recall kiểm định để chọn ngưỡng lọc.

| Phương án | IoU | Điểm | Sạch / giữ trong 60 mẫu | Giữ trên 640 | α* | Recall đêm mưa |
|---|---:|---:|---:|---:|---:|---:|
| Mặc định | 0,60 | 0,55 | 41/41 | 450 | 0,45 | 98,33% |
| Quét lưới | 0,60 | 0,70 | 41/41 | 450 | 0,45 | 98,33% |

**Thay đổi 0,00 điểm phần trăm.** Hai mặt nạ giữ mẫu giống nhau ở cả 640 vị trí. Sau khử rò rỉ và trùng lặp, hai phương án cùng còn 318 mẫu AI, thêm 407 mẫu Sim và cùng chọn ngưỡng quyết định 0,55. Mức 0,70 là một nghiệm đồng hạng. Chưa có lợi ích đo được để thay mức mặc định. Cần kiểm tra lại trên nhóm được gán nhãn độc lập vì 60 mẫu đã dùng khi chọn ngưỡng.

## ST2 · Chọn 50% mẫu gần biên quyết định

[Chương trình chọn mẫu](../stretch/hard_mining.py) dùng det-v1 huấn luyện trên 684 khung thật. Mỗi phương án lấy 362 trong 725 mẫu, làm tròn xuống. Khoảng cách trung bình tới xác suất 0,5 là 0,1552 khi chọn mẫu khó và 0,2886 khi chọn ngẫu nhiên không hoàn lại với seed 27.

![So sánh chọn ngẫu nhiên và chọn mẫu khó](../stretch/comparison.png)

Bảng ghi các điểm trên hai đường cong tại ngưỡng 0,50. Các cột chỉ số tính theo phần trăm.

| α | Recall đêm mưa ngẫu nhiên | Recall đêm mưa mẫu khó | F1 ngày ngẫu nhiên | F1 ngày mẫu khó |
|---:|---:|---:|---:|---:|
| 0,00 | 38,33 | 38,33 | 96,65 | 96,65 |
| 0,10 | 81,67 | 76,67 | 96,13 | 96,95 |
| 0,20 | 91,67 | 85,00 | 95,89 | 96,11 |
| 0,30 | 96,67 | 91,67 | 95,87 | 95,29 |
| 0,45 | **98,33** | 95,00 | **95,29** | 94,71 |
| 0,65 | 98,33 | **98,33** | 91,60 | **93,33** |
| 0,85 | 98,33 | 98,33 | 84,01 | 89,62 |

Ở α = 0,45, chọn ngẫu nhiên hơn 3,33 điểm phần trăm Recall đêm mưa. Đến α = 0,65, mẫu khó vẫn giữ được F1 và Recall ban ngày ở 93,33%, còn chọn ngẫu nhiên vi phạm sàn F1. Vì vậy α* lần lượt là 0,45 cho ngẫu nhiên và 0,65 cho mẫu khó.

Sau hiệu chuẩn, hai cách cùng đạt Recall đêm mưa 98,33%, F1 đêm mưa 99,16% và FPR ngày 5%. Ngưỡng lần lượt là 0,50 và 0,55. Trên lượt chạy này, chọn ngẫu nhiên đạt mục tiêu với tỷ trọng tổng hợp thấp hơn. Một seed chưa đủ để kết luận phương pháp nào ổn định hơn.

## Hướng dẫn chạy lại trên Windows PowerShell

Mở PowerShell tại thư mục gốc. Máy hiện có môi trường Python 3.12 trong `.venv`. Khi chuyển sang máy mới, dùng Python 3.12 tạo môi trường theo [SETUP.md](../SETUP.md). Giữ đúng mã học viên trong `MSHV.txt`. Chỉ cần gọi `gen-data` khi thiếu dữ liệu hoặc đổi mã học viên.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:MPLCONFIGDIR = "$PWD\.venv\mpl"
& $py run.py gen-data
& $py run.py preflight
& $py run.py check CP0
& $py -m pytest -q
& $py run.py all
& $py -m stretch.verify
& $py -m stretch.tune_trust
& $py -m stretch.hard_mining
& $py evaluate.py
& $py run.py submit-check
```

Để kiểm tra riêng từng phần, thay CP0 bằng CP1 đến CP5. Khi giảng viên phát gói cuối buổi, chạy `& $py evaluate.py --pack "đường-dẫn\t4d27-final-eval-pack.zip"`. Giữ gói này ngoài Git.

Xem [báo cáo chính](REPORT.md), [khai báo AI](REFLECTION.md) và [quy định nộp](../SUBMISSION.md). Kiểm tra lại kết quả và nội quy sử dụng AI trước khi công bố. LMS yêu cầu URL fork công khai và SHA đủ 40 ký tự của commit đã đẩy.
