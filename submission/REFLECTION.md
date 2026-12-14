# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Phần em thực hiện và cách sử dụng AI

Em đọc đề, phân tích nguyên nhân khiến mô hình bỏ sót người đi bộ và xe đạp trong đêm mưa, rồi lựa chọn phương pháp cho bài lab. Khi so sánh các tỷ lệ trộn, em quan tâm đến cả Recall đêm mưa và F1 ban ngày vì mô hình có thể phát hiện được nhiều vật thể hơn nhưng cũng báo nhầm nhiều hơn.

Em trực tiếp chạy thí nghiệm, kiểm tra kết quả trên bộ dữ liệu theo mã học viên và đối chiếu các đề xuất của Codex với số liệu thu được. Chẳng hạn, ở ngưỡng 0,50, tăng tỷ lệ dữ liệu tổng hợp từ 45% lên 65% vẫn cho Recall đêm mưa 98,33%, trong khi F1 ban ngày giảm từ 93,85% xuống 90,41%. Vì vậy, em chọn mức 45% để giữ F1 ban ngày trên mức sàn 92,65%.

OpenAI Codex đã soạn năm dự đoán ban đầu, viết mã cho năm mô-đun và phần mở rộng, sửa các lỗi B1–B4, chạy kiểm thử, phân tích số liệu và soạn bản thảo báo cáo.

## 2. Kiểm chứng độc lập

Một dự đoán ở CP0 cho rằng thêm dữ liệu AI chưa lọc có thể cải thiện Recall đêm mưa. Khi đối chiếu kết quả, em thấy mô hình gốc phát hiện đúng 23/60 trường hợp, còn mô hình chỉ bổ sung dữ liệu AI thô ở tỷ lệ 30% phát hiện đúng 19/60. Recall thực tế giảm từ 38,33% xuống 31,67%. Mức 51,67% trong bảng CP5 thuộc thí nghiệm có thêm cả dữ liệu mô phỏng. Qua đó, em rút ra rằng muốn đánh giá riêng một nguồn dữ liệu, cần giữ nguyên các nguồn khác và ngân sách huấn luyện.

Có thể kiểm tra lại mô hình bàn giao bằng lệnh `python -m stretch.verify` sau `python run.py all`. Mã kiểm tra đọc trọng số và bias đã xuất, tính xác suất bằng hàm sigmoid và đếm trực tiếp TP, FP, FN ở ngưỡng 0,55. Phép tính này độc lập với hàm `slice_metrics`.

| Điều kiện | TP | FP | FN | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Ban ngày quang đãng | 167 | 9 | 13 | 92,78% | 93,82% |
| Đêm mưa | 59 | 0 | 1 | 98,33% | 99,16% |

Tính tay từ các số đếm cho F1 đêm mưa bằng 118/119. Các chỉ số khớp với tệp bàn giao ở sai số dưới 10⁻⁶. Kiểm tra trực tiếp mặt nạ huấn luyện cũng cho thấy có 12 khung đêm mưa, nên dùng 24 khung theo tình huống minh họa sẽ tính sai ESS.
