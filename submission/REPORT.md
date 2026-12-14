# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603392
- **Họ và tên:** Nguyễn Tuấn Quang
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Năm giả thuyết dưới đây được ghi ở CP0 trước khi chạy thí nghiệm, với hỗ trợ của Codex.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall tăng ảo vì các khung liền nhau cùng cảnh có đặc trưng gần giống nhau. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể tăng nhẹ do thêm cảnh hiếm, nhưng nhiễu nhãn có thể làm giảm Recall ban ngày. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại làm đổi trọng số mà vẫn chỉ có 24 quan sát gốc. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Khớp log thật sẽ tốt hơn vì nhiễu quá rộng có thể xóa tín hiệu phân lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | F1 và Precision ban ngày sẽ cảnh báo nếu báo nhầm tăng, kể cả khi Recall còn cao. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

**Khi kiểm định trên cảnh mới, det-v1 bỏ sót 37 trong 60 trường hợp dương tính đêm mưa.** Recall chung đạt 84,64% vì nhóm ban ngày quang đãng chiếm 360/612 khung và có Recall 96,11%. Trung bình đều Recall của bốn nhóm đạt 81,39%. Cả hai con số tổng hợp đều che khuất mức 38,33% ở đêm mưa.

| Cách chia | Cảnh chung | Khung kiểm định rò rỉ | Recall đêm mưa |
|---|---:|---:|---:|
| Theo cảnh | 0 | 0/612 | 38,33% |
| Theo khung | 216 | 432/432 | 86,36% |

Chênh lệch là **+48,03 điểm phần trăm**. Các khung gần nhau thường chung nền, góc nhìn và vật thể, nên mô hình có thể nhận ra đặc trưng của cảnh đã gặp. Hai tập kiểm định khác cả kích thước và thành phần, vì vậy chênh lệch quan sát được không tách riêng hoàn toàn tác động của rò rỉ. Hàm chia theo nhóm giữ toàn bộ khung của mỗi cảnh ở cùng một phía và kiểm tra lại được 0 cảnh chung.

![Recall từng nhóm theo cách chia](../results/fig_cp1_slices.png)

## 3. Làm sạch dữ liệu sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Bước | Loại | Còn lại |
|---|---:|---:|
| Nguồn AI ban đầu | — | 640 |
| Điểm xác minh dưới 0,55 hoặc hộp rỗng | 63 | 577 |
| IoU dưới 0,60 | 63 | 514 |
| Vật thừa chưa gán nhãn | 64 | 450 |
| Cosine ≥ 0,95 với tập kiểm định | 20 | 430 |
| Cosine ≥ 0,95 với mẫu đã giữ | 112 | 318 |
| Thí nghiệm chọn mẫu khó của CP3 | 178 | 140 |

Mỗi mẫu chỉ được tính ở lý do loại đầu tiên. Cổng nhãn giữ 70,31% dữ liệu. Trên 60 mẫu kiểm tay, 41/41 mẫu giữ lại sạch và 19/19 mẫu bẩn bị loại. Kết quả 100% trên nhóm nhỏ này chưa bảo đảm mọi mẫu còn lại đều đúng nhãn. Lọc rò rỉ trước giúp tránh dùng một bản sao của cảnh kiểm định làm đại diện khi khử trùng.

CP3 ưu tiên mẫu gần xác suất 0,5 và dành tối thiểu 56 suất cho mỗi lớp nếu đủ mẫu. CP5 dùng cả 318 mẫu sạch theo mã điều phối.

Tập huấn luyện có 684 khung, gồm 12 khung đêm mưa. Nhân trọng số 15 cho nhóm này cho 672 + 12 × 15 = 852 lượt. **ESS = 852² / (672 + 12 × 15²) = 215,27**, trong khi 852 mẫu độc lập có trọng số bằng nhau cho ESS 852. Trọng số tập trung khiến một số ít cảnh chi phối kết quả. Nhân bản không tạo thêm quan sát độc lập.

![Số mẫu qua từng bước](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Trong 420 khung mô phỏng, 9 khung có NaN hoặc Inf và 4 khung có giá trị tuyệt đối trên 20. Còn 407 khung dùng được. Từ 90 khung đêm mưa chưa gán nhãn, tỷ lệ phần tử mất tín hiệu là **20,96%** và khoảng cách L2 giữa hai vector trung bình là **9,7491**.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|
| Chỉ dùng dữ liệu thật | 38,33% | 96,11% | 96,65% |
| Sim gốc đã loại lỗi render | 55,00% | 41,11% | 50,86% |
| Wide DR | 56,67% | 95,00% | 95,53% |
| Targeted DR | **96,67%** | 95,56% | 95,29% |

Ba cấu hình có Sim đều dành 30% trọng số cho mô phỏng. Sim gốc lệch thang đo và thiếu mất tín hiệu nên ranh giới phân lớp thay đổi mạnh, đặc biệt vào ban ngày. Wide DR làm rớt 78% phần tử và dao động biên độ tới ±340%, có thể đảo dấu đặc trưng. Mức này vượt xa log thực tế.

Targeted DR ước lượng trung bình và độ lệch chuẩn từng kênh từ phần còn tín hiệu, căn chỉnh Sim, thêm nhiễu ±15% cho hệ số co giãn rồi mô phỏng mất tín hiệu. Tách các số 0 ở bước đầu giúp tránh tính tác động mất tín hiệu hai lần. Recall đêm mưa tăng **41,67 điểm phần trăm** so với Sim gốc.

![So sánh bốn cấu hình](../results/fig_cp4_sim_dr.png)

## 5. Chọn tỷ lệ trộn và bàn giao det-v2 (CP5)

Tổng trọng số luôn bằng 684. Với α = 0,45, dữ liệu thật nhận 376,2 và 725 mẫu tổng hợp nhận 307,8. Khi quét α ở ngưỡng 0,50, mức sàn ban ngày là 92,65% cho F1 và 92,11% cho Recall.

| Phương án | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| det-v1, α = 0 | 38,33% | 96,65% |
| Lặp mẫu thật ×15 | 65,00% | 96,09% |
| AI chưa lọc + Sim gốc, α = 0,30 | 51,67% | 72,78% |
| AI sạch + Targeted DR, α = 0,30 | 95,00% | 94,71% |
| AI sạch + Targeted DR, α = 0,45 | **98,33%** | 93,85% |
| α = 0,65 | 98,33% | 90,41% |
| α = 0,85 | 98,33% | 83,78% |

Chọn **α* = 0,45**. Hai mức 0,65 và 0,85 không tăng Recall đêm mưa và đều vi phạm hai mức sàn ban ngày. Tại cùng α = 0,30, lọc và hiệu chỉnh giúp tăng Recall đêm mưa 43,33 điểm phần trăm so với trộn thô.

Sau khi quét 15 ngưỡng, **ngưỡng 0,55** cho F1 đêm mưa 99,16%, Recall 98,33% (59/60) và FPR ban ngày 5% (9/180). ECE trên toàn bộ tập kiểm định là 0,046175. Sau hiệu chuẩn, Precision, Recall và F1 ban ngày lần lượt là 94,89%, 92,78% và 93,82%. Mức giảm Recall 3,33 và F1 2,83 điểm phần trăm vẫn trong giới hạn 4 điểm.

Tập kiểm tra pha dữ liệu sinh dùng lại 240 mẫu tổng hợp trong kho huấn luyện và chỉ 60 mẫu thật. Ngay ở α = 0, Recall trên tập này đạt 63,16%, trong khi đêm mưa thật chỉ đạt 38,33%. Ở α = 0,85, chỉ số pha trộn vẫn đạt 96,05% dù F1 ban ngày giảm sâu. Dùng chỉ số này để phát hành sẽ bỏ qua cả sự khác biệt phân phối lẫn chi phí báo động giả.

![Đường cong theo tỷ lệ trộn](../results/fig_cp5_mixing.png)

### Bốn lỗi đã sửa

| Lỗi | Hàm | Hậu quả và cách sửa |
|---|---|---|
| B1 | `audit.optimism_gap` | Đảo dấu làm mức tăng ảo thành âm. Lấy Recall chia theo khung trừ Recall chia theo cảnh. |
| B2 | `label_trust.box_area` | Hai cạnh âm nhân nhau tạo diện tích dương giả. Chặn từng cạnh ở 0 trước khi nhân. |
| B3 | `sim_adapt.channel_mean_std` | Dùng thống kê chung làm mất khác biệt giữa 32 kênh. Tính dọc trục mẫu và chặn độ lệch chuẩn từ dưới tại 10⁻⁶. |
| B4 | `mixing.expected_calibration_error` | Trung bình đều làm nhóm ít mẫu có ảnh hưởng quá lớn. Nhân sai số từng nhóm với tỷ lệ mẫu của nhóm. |

### Thử thách mở

`build_v2_recipe` thử riêng nguồn AI sạch, Sim đã hiệu chỉnh và cả hai nguồn. Ba lần mô phỏng mất tín hiệu giúp giảm phụ thuộc vào một lần lấy mẫu. Mỗi phương án cân bằng lớp theo căn bậc hai của nghịch đảo tần suất và thử tăng trọng số khung đêm mưa thật trong cùng ngân sách. Hàm chọn theo F1 kiểm định, phạt mạnh nếu F1 ban ngày giảm quá 2 điểm phần trăm, rồi hiệu chỉnh độ tự tin bằng nhiệt độ tối thiểu hóa log loss. Ngưỡng được đổi cùng thang để giữ nguyên quyết định.

Đây là phép thử riêng của `evaluate.py`. Tệp bàn giao do `run.py all` tạo theo quy trình CP5 chuẩn. P1 và P2 đã được dùng khi điều chỉnh phương án nên điểm xem trước không phải ước lượng độc lập trên E1–E5.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng.** Chia theo khung tăng 48,03 điểm phần trăm, với toàn bộ 432 khung kiểm định thuộc cảnh đã gặp.
2. **Đúng một phần.** Thử riêng AI thô ở α = 0,30 bằng `stretch.verify` cho Recall ban ngày giảm xuống 93,33% như dự đoán. Recall đêm mưa cũng giảm từ 38,33% xuống 31,67%, trái dự đoán. Mô hình chỉ tìm đúng 19/60 và báo nhầm 36 lần. Nhiễu nhãn là một nguyên nhân có thể có. Đối chứng 51,67% của CP5 còn dùng thêm Sim nên không thể quy mức tăng đó cho riêng AI.
3. **Đúng.** Ví dụ 24 × 15 trong đề vẫn chỉ có 24 khung gốc. Gói cá nhân thực tế có 12 khung huấn luyện đêm mưa, ESS toàn tập chỉ bằng 25,27% số lượt danh nghĩa.
4. **Đúng.** Targeted DR vượt Wide DR 40 điểm phần trăm Recall đêm mưa nhờ giữ được nhiều tín hiệu phân lớp hơn.
5. **Đúng.** Với α = 0,85, có 35 báo nhầm ban ngày. Precision còn 81,58%, F1 còn 83,78% và Recall cũng giảm còn 86,11%.

**Bàn giao để kiểm định tiếp.** Trên nhóm ban ngày bị che khuất, Recall giảm từ 94,44% xuống 86,11%. Buổi 13 cần phát lại các cảnh độc lập có người bị che khuất và mưa đêm, so sánh hai phiên bản trên cùng hành trình, đếm bỏ sót liên tiếp và lần phanh nhầm. Kiểm thử vòng kín với ngưỡng 0,55 và kiểm tra lại FPR vì kết quả hiện vừa chạm 5%. Chưa có bằng chứng trên tập độc lập để quyết định phát hành.

[Xem hai thí nghiệm mở rộng và hướng dẫn chạy lại](STRETCH.md)
