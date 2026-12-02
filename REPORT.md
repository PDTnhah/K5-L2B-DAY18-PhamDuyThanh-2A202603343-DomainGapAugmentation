# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603343
Link fork GitHub: https://github.com/PDTnhah/K5-L2B-DAY18-PhamDuyThanh-2A202603343-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Colab (GPU T4)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Gán sẵn (car / person) | Sau khi rà (car / person) | Giữ | Chỉnh | Thêm | Xóa |
|---|---|---|---:|---:|---:|---:|
| test (24 ảnh) | 111 / 32 | 109 / 23 | 132 | 0 | 0 | 11 |
| train (30 ảnh) | 166 / 11 | 141 / 11 | 150 | 1 | 1 | 26 |

**Lỗi của nhãn gán sẵn (YOLO26x):**
- **Nắp capo của xe mình bị gán thành `car`:** box rộng khoảng 250 px nằm sát đáy ảnh (y từ 268 đến 300). Mình đã xóa cả 26 box loại này ở tập train, phần lớn ảnh có 2 box chồng nhau, ví dụ `r047`, `r050`, `r061`. Ở tập test có 1 box như vậy trong `r030`, cũng đã xóa.
- **Người đang đạp xe bị gán thành `person`:** đã xóa 9 box ở tập test (`r011` có 2 box, `r012`, `r014`, `r018`, `r025`, `r031`, `r033`, `r034`). Khi phóng to đều thấy rõ xe đạp dưới người.
- **Bỏ sót:** `r053` có một xe van trắng sau bụi cây ở dải phân cách (khoảng 72×29 px) chưa có box. Mình đã thêm box `car`.
- **Box lệch:** ở `r045`, box xe SUV tối màu bị cắt ở mép trái lại tràn sang xe bạc bên cạnh (rộng 47 px). Mình đã thu lại còn 36 px, sát phần nhìn thấy của xe.

**Trường hợp khó quyết định:** ở `r030`, nhãn gán sẵn có một box `car` nhỏ (10×19 px) quanh một vật màu trắng nằm sau thân cây. Vật bị che một nửa nên mình không phân biệt được là đuôi xe hay người. Ngoài ra, chiều rộng của nó dưới ngưỡng khoảng 12 px theo quy tắc. Mình chọn xóa, vì giữ một box không chắc đúng lớp sẽ phạt model khi model không phát hiện vật này. Một ca khó khác là xe tải thùng Penske ở `r011`. Xe này to gần bằng xe buýt, nhưng mình vẫn giữ là `car`, vì quy tắc tính xe tải vào lớp `car` và chỉ loại xe buýt.

**Còn sót:** khi soát lại `results/test_labels.jpg` và `results/train_labels.jpg` sau khi train, mình thấy vẫn còn 3 box nắp capo chưa xóa: 1 box ở `r019` (test) và 2 box ở `r067` (train). Mọi số liệu ở mục 2–4 được tính với bộ nhãn còn 3 box này. Vì vậy mọi model đều bị tính là bỏ sót 1 "xe" ở `r019`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 66.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.6 | 63.4 | 19.8 | 83.3 |
| synth_only | 33.1 | 42.3 | 23.9 | 99.8 |

- **Gap 66.7 điểm:** `synth_only` đạt 99.8 trên ảnh mô phỏng nhưng chỉ 33.1 trên ảnh thật. Lỗi chủ yếu là bỏ sót. Precision vẫn cao (90.2) nhưng recall chỉ 28.0: model tìm được 32/109 xe, bằng một nửa `real_only` (64/109).
- **Vật bị bỏ sót** (`synth_only_misses.jpg`):
  - `r028`: sót 12/13 xe và 4/4 người. Model chỉ thấy chiếc bán tải trắng sát camera, còn các xe đỗ nối đuôi ở xa, cao khoảng 15–20 px, đều bị sót.
  - `r020`: sót 10/12 xe. Model chỉ thấy hai xe cỡ vừa giữa đường.
  - `r015`: hai xe trắng đỗ sát mép phải, bị cắt khung, cũng bị sót. `real_only` vẫn tìm được cả hai.
- **Khác biệt giữa hai miền:**
  - Mật độ vật: ảnh thật có khoảng 4,5 xe mỗi ảnh, xe đỗ san sát và che nhau, box xe cao trung vị khoảng 20 px. Ảnh CARLA thưa, chỉ 0–2 vật trên con đường trống, người cao trung vị khoảng 70 px.
  - Điều kiện chụp: trong 448 ảnh mô phỏng có 224 ảnh đêm, 224 ảnh mưa và chỉ 112 ảnh ban ngày trời quang. Cả 24 ảnh thật đều chụp ban ngày, khô ráo, qua kính lái có vệt phản chiếu.
- **Riêng lớp person:** `synth_only` (23.9) nhỉnh hơn `real_only` (19.8), vì 30 ảnh train thật chỉ có 11 người. Ảnh mô phỏng bù được lớp này.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

**Thiết lập chung:**
- Mọi lượt giữ cố định 30 ảnh thật, 400 bước, `imgsz` 480, `freeze` 10 và seed 0.
- **Ảnh mô phỏng không qua lọc.** Mình không dùng `night`, `rain`, `fog`, `min_car` hay `exclude`, nên lab lấy ngẫu nhiên theo seed.
  - 200 ảnh: 100 ảnh đêm, 95 ảnh mưa, 49 ảnh sương, 56 ảnh ban ngày trời quang.
  - 100 ảnh (`thu2`): 54 ảnh đêm, 46 ảnh mưa, 25 ảnh ban ngày trời quang.
- `thu1`, `thu3` và `thu4` dùng cùng `train.txt`, nên ba lượt này chỉ khác nhau ở augmentation.
- Mình không sửa `scripts/augment.py` và không dùng augmentation offline.

| Lượt | Thay đổi | AP50 thật | car | person | Recall | TP / FP |
|---|---|---:|---:|---:|---:|---|
| real_only | 30 ảnh thật | 41.6 | 63.4 | 19.8 | 53.8 | 71 / 32 |
| thu1 | + 200 synth | 48.7 | 66.0 | 31.4 | 53.0 | 70 / 27 |
| thu2 | thu1, 200 → 100 synth | 50.4 | 64.7 | 36.0 | 56.1 | 74 / 25 |
| thu3 | thu1 + fliplr, HSV | 51.5 | 70.7 | 32.3 | 54.5 | 72 / 27 |
| thu4 | thu1 + mosaic, mixup | 55.3 | 69.2 | 41.4 | 56.8 | 75 / 30 |

**thu1: thêm 200 ảnh mô phỏng**
- Giả thuyết: ảnh train thật chỉ có 11 người, nên thêm ảnh CARLA (có 204 người) sẽ tăng AP50 lớp person.
- Kết quả: AP50 48.7 (+7.1). Person tăng từ 19.8 lên 31.4, car chỉ tăng 2.6.
  - Số vật tìm được gần như không đổi (70 so với 71), nhưng dự đoán sai giảm từ 32 xuống 27. Vậy phần tăng đến từ việc model chấm độ tin cậy tốt hơn, không phải tìm thêm vật.
  - Ảnh thật chỉ được thấy 14 lần (14 epoch) so với 100 lần ở `real_only`. Ở `r028`, số xe bị sót tăng từ 9 lên 11.
- Quyết định: giảm số ảnh mô phỏng để ảnh thật chiếm tỉ lệ lớn hơn.

**thu2: giảm từ 200 xuống 100 ảnh mô phỏng**
- Giả thuyết: ảnh thật chiếm 23% tập train thay vì 13%, và lượt chạy có 24 epoch, nên model bớt lệch về miền mô phỏng.
- Kết quả: AP50 50.4 (+1.7 so với `thu1`), recall 56.1, person 36.0. Ở `r020`, số xe bị sót giảm từ 5 xuống 3. Tuy vậy, 1.7 điểm chỉ ứng với khoảng 4 box trên 132 box, nên mình coi kết quả này ngang `thu1`.
- Quyết định: giữ `thu1` làm nền để đo riêng tác động của augmentation trên cùng tập ảnh.

**thu3: augmentation đơn giản** (`thu1` + `fliplr` 0.5, `hsv_h` 0.015, `hsv_s` 0.5, `hsv_v` 0.4)
- Giả thuyết: cảnh đường phố gần như đối xứng trái–phải, và đổi màu, độ sáng giúp model bớt phụ thuộc vào màu của CARLA.
- Soát `thu3_batch.jpg`:
  - `train-s-01-0010` bị lật: xe chuyển sang phải, người sang trái, box đi theo vật.
  - Chữ "CARLA" trên xe buýt ở `train-s-01-0030` bị ngược.
  - Độ sáng và màu viền đệm thay đổi. Box vẫn sát vật, không mất vật nào.
- Kết quả: AP50 51.5 (+2.8 so với `thu1`). Car tăng lên 70.7 (+4.7), person gần như không đổi (32.3) và số người tìm được giảm từ 7 xuống 6.
- Quyết định: augmentation đơn giản chủ yếu giúp lớp xe. Thử tiếp augmentation ghép ảnh cho vật nhỏ và lớp person.

**thu4: augmentation nâng cao** (`thu1` + `mosaic` 1.0, `mixup` 0.1)
- Giả thuyết: mosaic thu nhỏ vật, giống xe và người ở xa trong ảnh thật, và tạo ra cảnh đông vật.
- Soát `thu4_batch.jpg`:
  - Mỗi ảnh ghép từ 4 ô. Ở `train-s-02-0075` có bóng tòa nhà của ảnh khác chồng lên (mixup).
  - Có nhãn nhiễu do vật bị cắt ở mép ô. Ở ô `train-s-03-0004`, người chỉ còn một dải vài pixel ở mép phải mà vẫn giữ box person. Ở `train-s-01-0030`, người chỉ còn một phần thân.
  - Mosaic chỉ chạy 11/14 epoch vì `close_mosaic` là 3.
- Kết quả: AP50 55.3, cao nhất (+6.6 so với `thu1`), person 41.4, recall 56.8. Đổi lại, dự đoán sai tăng lên 30.
  - Mức cải thiện không đều: `r011` và `r021` chỉ còn sót 1 xe, nhưng `r020` sót 8 xe (so với 5 ở `thu1`).
- Quyết định: chọn `thu4`.

**Ghi chú:** 8 ảnh trong batch đầu của `thu1`, `thu3` và `thu4` đều là ảnh mô phỏng, vì ảnh thật chỉ chiếm 13% tập train, nên mình chưa soát được ảnh thật sau biến đổi. Hướng tiếp theo (chưa chạy) là gộp mosaic, mixup, fliplr và HSV với 100 ảnh mô phỏng, dùng `night: 0` và tăng `real` lên 2–3.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.6 | 63.4 | 19.8 | 53.8 | 68.9 | 83.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.1 | 42.3 | 23.9 | 28.0 | 90.2 | 99.8 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 55.3 | 69.2 | 41.4 | 56.8 | 71.4 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 51.5 | 70.7 | 32.3 | 54.5 | 72.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.4 | 64.7 | 36.0 | 56.1 | 74.7 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 48.7 | 66.0 | 31.4 | 53.0 | 72.2 | 99.8 |

- **Cấu hình đã chọn: `thu4`.** Gồm 30 ảnh thật, 200 ảnh mô phỏng (seed 0), `mosaic` 1.0, `mixup` 0.1, 400 bước, `imgsz` 480, `freeze` 10.
- **So với `real_only`: +13.7 điểm AP50** (41.6 → 55.3).
  - Person: +21.6 (19.8 → 41.4).
  - Car: +5.8 (63.4 → 69.2).
  - Recall: 53.8 → 56.8. Precision: 68.9 → 71.4.
- **Kết luận:**
  - Ảnh mô phỏng chỉ có ích khi trộn với ảnh thật: `thu4` hơn `synth_only` 22.2 điểm.
  - Trên cùng tập ảnh, mosaic và mixup (+6.6) giúp nhiều hơn fliplr và HSV (+2.8). Điều này khớp với mục 2: vấn đề chính là vật nhỏ và cảnh đông vật.
  - AP50 trên ảnh mô phỏng đạt 99.8 ở mọi lượt có trộn, nên chỉ số này không giúp chọn cấu hình.
- **Giới hạn:**
  - `thu4` được chọn trên chính 24 ảnh dùng để so sánh, nên con số 55.3 bị lạc quan. Trên tập chấm riêng, mức tăng có thể thấp hơn 13.7 điểm.
  - Tập so sánh nhỏ: 132 box, chỉ 23 người. Mỗi người tìm thêm hoặc bỏ sót làm recall lớp person đổi khoảng 4 điểm. Khoảng cách `thu4`–`thu3` (3.8 điểm) và `thu2`–`thu1` (1.7 điểm) chỉ tương đương vài box.
  - Mỗi cấu hình mới chạy một seed. Cần chạy thêm seed và đánh giá trên một tập ảnh thật riêng để kết luận chắc chắn.
