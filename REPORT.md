# Báo cáo Day 18

Mã số: 2A202603071
Link fork GitHub: https://github.com/DaoVuNgocAnh1709/K5-L2-DAY18-DaoVuNgocAnh-2A202603071-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU T4)

## 1. Dữ liệu và rà nhãn

Quá trình rà nhãn được thực hiện thủ công trên từng ảnh bằng `offline/label_test.html` và `offline/label_train.html`, sau đó xuất và kiểm tra bằng lệnh `python scripts/lab.py labels`. Kết quả thống kê:

- `test_real` (24 ảnh): 103 `car`, 26 `person`. So với nhãn YOLO26x gán sẵn: giữ nguyên 106, chỉnh 17, thêm 6, xóa 20.
- `real_train` (30 ảnh): 139 `car`, 15 `person`. So với nhãn gán sẵn: giữ nguyên 136, chỉnh 7, thêm 11, xóa 34.

Nhãn gán sẵn hay bị thừa box trên các xe quá nhỏ ở xa (dưới khoảng 12×12 px) hoặc nhận nhầm người đang đi xe đạp/xe máy thành `person`. Ví dụ ở `r031.jpg` phải xóa 2 box `car` và 1 box `person`, ở `r067.jpg` xóa 4 box `car`, ở `r011.jpg` xóa 1 `car` và 1 `person`. Ngược lại, YOLO26x cũng bỏ sót vài đối tượng đứng trong bóng râm hoặc bị che một phần như ở `r026.jpg` (thêm 1 `person`) và `r075.jpg` (thêm 2 `car`). Ca khó quyết định nhất khi rà là vài hình người ở xa khá mờ, khó phân biệt là người đứng ôm đồ/bế em bé hay đang đi xe và kích thước sát ngưỡng 12×12 px. Cách xử lý nhất quán là xem tọa độ chiều rộng × chiều cao trên công cụ (lấy mốc `w × h >= 144`) và chỉ giữ box khi xác định rõ là người đi bộ hoặc đứng, kéo box sát phần nhìn thấy.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.5 | 64.0 | 35.1 | 91.9 |
| synth_only | 31.5 | 39.1 | 23.9 | 95.5 |

Chạy `synth_only` cho thấy AP50 trên ảnh synth rất cao (95.5) nhưng đem sang ảnh thật chỉ còn 31.5, lệch tới 64.0 điểm (Recall ảnh thật tụt xuống 25.6%). Mở `results/synth_only_misses.jpg` thấy lỗi bỏ sót rất rõ: ảnh `r028.jpg` bị sót gần hết các xe đậu hai bên và sót luôn cả chiếc bán tải trắng rất to ở góc phải; ảnh `r019.jpg` cũng sót chiếc bán tải chạy ngay phía trước, mấy xe đậu lề phải và người đi bộ bên vỉa hè trái. Khác biệt lớn nhất giữa hai nguồn ảnh là ảnh CARLA có ánh sáng khá đều, đường thoáng, ít bóng đổ gắt và có tới một nửa là cảnh đêm hoặc mưa/sương mù, trong khi ảnh thật chụp qua kính lái hay bị ngược sáng, phản chiếu kính, bóng cây tối và nhiều xe đậu san sát che nhau.

## 3. Quá trình thử nghiệm

Kiểm tra `data/synth.csv` cho thấy trong 448 ảnh CARLA có 224 ảnh đêm, 224 ảnh mưa, 112 ảnh sương mù và chỉ có 112 ảnh ban ngày trời quang (`night=0, rain=0, fog=0`), nên các thử nghiệm đi theo thứ tự từ trộn thẳng đến lọc thời tiết rồi mới thêm dần augmentation:

1. **`thu1` (`real=1`, `synth=200`, 400 bước, `imgsz=480`, `freeze=10`):** Trộn thêm 200 ảnh synth ngẫu nhiên để xem AP50 có tăng không. Kết quả lên 54.1 (+4.6 so với `real_only`), `car` nhảy lên 72.5 nhưng `person` gần như đứng yên (35.7). Do 200 ảnh synth (lẫn nhiều ảnh đêm/mưa) làm loãng 30 ảnh thật, lượt sau giảm synth xuống 100, lọc chỉ lấy ảnh ban ngày và lặp `real=2`.
2. **`thu2` (`real=2`, 100 synth `night=0, rain=0, fog=0`, 400 bước):** Điểm đạt 52.0 (vẫn hơn `real_only` 2.5 điểm nhưng thấp hơn `thu1` một chút). Có thể do tổng số ảnh là 160 mà 400 bước chưa đủ và chưa có augmentation. Giữ bộ dữ liệu lọc này để thử thêm augmentation đơn giản và tăng số bước.
3. **`thu3` (Augmentation đơn giản riêng: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`, 600 bước):** AP50 thật bật lên 60.8 (+11.3 điểm so với `real_only`), đáng chú ý nhất là `person` tăng từ 35.1 lên 50.4 và Recall lên 65.9%. Mở `results/thu3_batch.jpg` kiểm tra thấy ảnh đổi màu và co giãn vừa phải, box vẫn bám sát người và xe. Tiếp theo thử bật thêm augmentation nâng cao online.
4. **`thu4` (Thêm `mosaic=0.8`, `mixup=0.1`, 800 bước):** Điểm tụt xuống 54.1 (`person` rớt về 38.5). Xem `results/thu4_batch.jpg` thấy ảnh gốc vốn chỉ 480×300, ghép mosaic 4 ảnh làm người đi bộ bị nhỏ hẳn đi và hay bị cắt mất nửa thân. Vì vậy chuyển sang hướng offline augmentation để kéo màu synth gần ảnh thật hơn.
5. **`thu5` (`real=3`, offline `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=3`, `paste_person=3`, `blur=0.6`, `jpeg=30`, `mosaic=0.7`, 1000 bước):** Điểm nhích lại lên 56.4 (`person` lên 43.8 so với `thu4`) nhưng vẫn thua `thu3`. Nguyên nhân có thể do vẫn còn bật `mosaic=0.7` và ảnh synth (gốc + bản sao) nhiều hơn ảnh thật, nên lượt tiếp theo thử tăng `imgsz=640` và mở khóa toàn mạng (`freeze=0`).
6. **`thu6` (`real=4`, giữ offline giống `thu5`, `imgsz=640`, `freeze=0`, 1200 bước):** `car` lên cao nhất từ đầu tới giờ (72.8) nhưng `person` lại giảm về 40.2, AP50 chung chỉ đạt 56.5. Mở hết backbone (`freeze=0`) khi ảnh thật chỉ có 30 ảnh gốc dễ bị overfit vào xe mà làm kém nhận diện người. Từ đây quay lại công thức tốt nhất là `thu3` (giữ `freeze=10`, tắt hẳn `mosaic`/`mixup`) rồi chỉ nâng `imgsz=640`.
7. **`thu7` (Giữ cấu hình `thu3`, nâng `imgsz=640`, `iterations=800`, `freeze=10`, không `mosaic`):** AP50 thật tăng vọt lên **67.3** (+17.8 điểm so với `real_only`), `car` đạt 74.9, `person` đạt 59.7, Precision đạt 75.7%. Kiểm tra `results/thu7_batch.jpg` thấy box trên cả ảnh thật (`r066.jpg`, `r051.jpg`, `r069.jpg`) lẫn ảnh CARLA (`m012.jpg`, `train-s-03-0051.jpg`) đều khớp rõ ràng. So `results/thu7_misses.jpg` với `synth_only_misses.jpg` thấy các xe lớn ở `r028.jpg` và `r019.jpg` đã bắt được hết, chỉ còn sót vài người đứng rất xa hoặc xe khuất sâu.
8. **`thu8` (Từ `thu7`, thêm offline nhẹ `style="fda"`, `paste_car=2`, `paste_person=2`, `real=3`, 1000 bước, không `mosaic`):** Đạt 65.8 AP50 (Recall cao nhất 67.4%), tốt hơn `thu5`/`thu6` gần 10 điểm khi đã tắt `mosaic` và giữ `freeze=10`, nhưng vẫn thấp hơn `thu7` 1.5 điểm. Mở `results/thu8_augmented.jpg` nhìn trực tiếp thấy rõ nguyên nhân: `fda` làm mặt đường và thân xe buýt CARLA bị loang mảng màu xanh/vàng hơi giả, còn vài xe dán bằng `paste_car` bị chồng sát nhau trước thân xe buýt trông không tự nhiên. Vì thế chọn `thu7` làm cấu hình cuối.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.5 | 64.0 | 35.1 | 53.5 | 70.4 | 91.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.5 | 39.1 | 23.9 | 25.6 | 78.6 | 95.5 |
| thu7 | 60+100+0 | 800 | 640 | 10 | 67.3 | 74.9 | 59.7 | 65.1 | 75.7 | 99.8 |
| thu8 | 90+100+100 | 1000 | 640 | 10 | 65.8 | 74.5 | 57.0 | 67.4 | 73.7 | 99.8 |
| thu3 | 60+100+0 | 600 | 480 | 10 | 60.8 | 71.2 | 50.4 | 65.9 | 72.6 | 97.7 |
| thu6 | 120+100+100 | 1200 | 640 | 0 | 56.5 | 72.8 | 40.2 | 65.1 | 71.8 | 99.3 |
| thu5 | 90+100+100 | 1000 | 480 | 10 | 56.4 | 69.0 | 43.8 | 60.5 | 74.3 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.1 | 72.5 | 35.7 | 55.0 | 76.3 | 100.0 |
| thu4 | 60+100+0 | 800 | 480 | 10 | 54.1 | 69.8 | 38.5 | 61.2 | 72.5 | 99.5 |
| thu2 | 60+100+0 | 400 | 480 | 10 | 52.0 | 70.9 | 33.0 | 55.8 | 76.6 | 99.8 |

Cấu hình được chọn là **`thu7`**, đạt **67.3 AP50** trên tập 24 ảnh thật, tăng **+17.8 điểm AP50** so với baseline `real_only` (49.5). Trong đó `car` tăng từ 64.0 lên 74.9 và `person` tăng từ 35.1 lên 59.7. Qua các lượt thử, ba yếu tố hiệu quả nhất với bài này là lọc ảnh synth ban ngày cho đỡ lệch miền, giữ `freeze=10` cùng augmentation đơn giản (tránh `mosaic` làm nhỏ người đi bộ) và nâng `imgsz=640`.

Giới hạn của kết luận này là toàn bộ 8 thử nghiệm đều được so sánh và chọn cấu hình tốt nhất trên cùng một tập chỉ có **24 ảnh `test_real`**. Vì tập so sánh rất nhỏ (nhất là lớp `person` chỉ có 26 box chuẩn), việc thử đi thử lại rồi chọn cấu hình cao điểm nhất dễ bị thiên lệch vào đúng 24 ảnh này, nên khi chạy trên tập chấm riêng của Coach mức tăng có thể không cao bằng +17.8 điểm. Ngoài ra, chênh lệch nhỏ như 1.5 điểm giữa `thu7` và `thu8` hoàn toàn có thể do yếu tố ngẫu nhiên của `seed=0` khi lấy mẫu ảnh synth và chia batch.
