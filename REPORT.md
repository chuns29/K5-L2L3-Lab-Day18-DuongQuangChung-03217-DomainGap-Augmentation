# Báo cáo Day 18

Mã số: 03217
Link fork GitHub: https://github.com/chuns29/K5-L2L3-Lab-Day18-DuongQuangChung-03217-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows, CPU Intel Core i9-13900H; Python 3.13.9, PyTorch 2.15.0+cpu, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Đã tạo bản nhãn đề xuất có AI hỗ trợ cho 24 ảnh test_real và 30 ảnh real_train. Theo lệnh labels, tập test giữ nguyên 130 box, chỉnh 3, thêm 2 và xóa 10; tập train giữ nguyên 144 box, chỉnh 1, thêm 2 và xóa 32. Đây là số đếm ghép box của công cụ, không phải số thao tác sửa thủ công. Bộ nhãn test hiện có 106 car và 29 person, bộ train có 134 car và 13 person.

Các sửa đổi gồm bỏ box ôm nắp ca-pô của xe gắn camera như r045.jpg, bỏ người đang đi xe đạp ở r018.jpg, chỉnh box xe chồng sang xe bên cạnh ở r015.jpg và thêm hai người bị bỏ sót trong r058.jpg. Trường hợp khó là r011.jpg có người gần xe đạp ở vùng tối, cần phân biệt đang đi xe hay đứng cạnh xe; r028.jpg có xe đỗ che khuất nhau nên cần kiểm box theo phần nhìn thấy. Nhật ký đề xuất nằm trong results/label_review_audit.txt; ảnh tổng hợp là results/test_labels.jpg và results/train_labels.jpg. Người học đã xác nhận kiểm tra lại và đồng ý với bộ nhãn hiện tại trước khi nộp. Việc rà nhãn có AI hỗ trợ được ghi rõ để minh bạch quá trình thực hiện. Nếu chỉnh XML sau khi kiểm lại, cần chạy labels và train lại cả sáu lượt để kết quả khớp cùng bộ nhãn.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.4 | 65.0 | 49.8 | 93.1 |
| synth_only | 37.0 | 45.5 | 28.5 | 99.8 |

Hai baseline được chạy với seed 0, YOLO26n khởi tạo từ cùng trọng số pretrained, imgsz 480, freeze 10, mục tiêu 400 iterations và không augmentation. real_only dùng 30 ảnh thật, còn synth_only dùng 448 ảnh mô phỏng. Script làm tròn lên epoch đầy đủ: real_only chạy 100 epoch (400 batch), synth_only chạy 8 epoch (448 batch). Cả hai được đánh giá trên cùng 24 ảnh thật và 24 ảnh mô phỏng. Các kết quả này dùng bộ nhãn đề xuất có AI hỗ trợ ở phần 1, đã được người học xác nhận kiểm tra lại; nếu sửa nhãn thì cần chạy lại cả hai baseline.

Domain gap của synth_only là 99.8 − 37.0 = 62.8 điểm AP50. Trên ảnh thật, real_only cao hơn synth_only 20.4 điểm AP50, dù số ảnh train ít hơn. AP50 person của synth_only chỉ đạt 28.5, thấp hơn car 45.5. Ở ngưỡng tin cậy 0.25, recall chung của synth_only là 28.9%, trong khi precision là 88.6%: model dự đoán khá ít và bỏ sót nhiều vật thể. AP50 cao trên tập synthetic không bảo đảm chất lượng tương đương trên ảnh thật.

Trong [ảnh bỏ sót của synth_only](results/synth_only_misses.jpg), ô r028.jpg ở góc trên bên trái có người đi bộ giữa đường, khoảng x=230–249, y=134–180, được đánh dấu đỏ vì không có dự đoán cùng lớp đạt IoU 0.5 ở ngưỡng tin cậy 0.25. Xe lớn sát camera bên phải được tìm thấy, trong khi nhiều xe xa và người đi bộ bị bỏ sót. Ảnh thật này có bóng cây, nền tối và nhiều xe che khuất nhau; [batch synthetic](results/synth_only_batch.jpg) cho thấy nhiều cảnh vật thể thưa hơn, bề mặt và ánh sáng dựng từ simulator, có mưa/sương hoặc ban đêm. Khác biệt về kích thước vật thể, che khuất, kết cấu và ánh sáng có thể góp phần gây lỗi; đây là giả thuyết từ quan sát, chưa phải kết luận nhân quả. Hai tập đánh giá chỉ có 24 ảnh mỗi tập và khác bố cục/số vật thể, nên gap cũng chịu ảnh hưởng của cách lấy mẫu.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Chuỗi gồm bốn thử nghiệm ngoài hai baseline. Mỗi lượt khởi tạo lại từ cùng trọng số YOLO26n pretrained, giữ seed 0, real=1 (30 ảnh thật), imgsz=480, freeze=10 và mục tiêu 400 iterations. Không sửa scripts/lab.py, scripts/augment.py hay hai cấu hình baseline. Các lượt dùng cùng bộ nhãn có AI hỗ trợ đã nêu ở mục 2; người học đã xác nhận kiểm tra lại trước khi chốt bài.

Cách chọn synthetic: chưa lọc theo map, ngày/đêm, mưa, sương, số vật thể và chưa dùng danh sách exclude. Giữ toàn bộ 448 ảnh làm nguồn ứng viên để tập trung kiểm tra số lượng và augmentation trước. Script sắp ảnh theo SHA-256 của seed và ID rồi lấy đủ count, không lấy từ test_real hay test_synth để train. Đã kiểm tra 100 ảnh của thu2 là tập con của 200 ảnh thu1, và thu2/thu3/thu4 dùng đúng cùng 100 ảnh. Bộ 200 ảnh gồm 100 ngày, 100 đêm, 95 ảnh mưa và 49 ảnh sương; bộ 100 ảnh gồm 46 ngày, 54 đêm, 46 ảnh mưa và 29 ảnh sương. Các điều kiện mưa, sương và đêm có thể cùng xuất hiện nên không cộng các nhóm này để tính tổng ảnh. Danh sách thực tế nằm trong datasets/thu1/train.txt đến datasets/thu4/train.txt.

| Lượt | Thật + synthetic | Augmentation lúc train | AP50 thật | car | person | AP50 synth | Chênh với lượt trước | Chênh với real_only |
|---|---|---|---:|---:|---:|---:|---:|---:|
| thu1 | 30 + 200 | Không | 56.9 | 64.5 | 49.2 | 99.8 | -0.5 so với real_only | -0.5 |
| thu2 | 30 + 100 | Không | 60.0 | 63.3 | 56.7 | 99.8 | +3.1 | +2.6 |
| thu3 | 30 + 100 | fliplr=0.5 | 62.2 | 67.7 | 56.7 | 99.8 | +2.2 | +4.8 |
| thu4 | 30 + 100 | fliplr=0.5, mosaic=0.5 | 65.2 | 67.2 | 63.1 | 99.7 | +3.0 | +7.8 |

Lượt thu1 kiểm tra giả thuyết thêm 200 ảnh synthetic giúp tăng đa dạng so với real_only. Kết quả AP50 thật 56.9, giảm 0.5 điểm, nên chưa có bằng chứng cải thiện ở lượt này. Trong [thu1_batch.jpg](results/thu1_batch.jpg), người và xe còn nhận ra được, box theo vật thể; batch đầu tình cờ chỉ có ảnh synthetic dù danh sách train có đủ 30 ảnh thật. [thu1_misses.jpg](results/thu1_misses.jpg) vẫn có nhiều box đỏ ở xe xa và người trong r028.jpg. Quyết định tiếp theo là giảm synthetic xuống 100, tăng tỷ trọng ảnh thật từ 30/230 (13.0%) lên 30/130 (23.1%), giữ nguyên các tùy chọn khác.

Lượt thu2 kiểm tra giả thuyết giảm tỷ trọng synthetic sẽ giúp model phù hợp ảnh thật hơn. AP50 thật đạt 60.0, cao hơn thu1 3.1 điểm; person tăng từ 49.2 lên 56.7 trong khi car giảm từ 64.5 xuống 63.3. [thu2_batch.jpg](results/thu2_batch.jpg) có cả ảnh thật r059.jpg, r046.jpg và ảnh mô phỏng, box xe vẫn ở đúng vị trí. [thu2_misses.jpg](results/thu2_misses.jpg) cho thấy xe xa và người bị che vẫn là vấn đề. Quyết định giữ bộ trộn 100 synthetic để đo riêng tác động của augmentation đơn giản.

Lượt thu3 chỉ thêm fliplr=0.5 so với thu2, với giả thuyết giảm phụ thuộc hướng xe/người. AP50 thật đạt 62.2, tăng 2.2 điểm; car tăng lên 67.7, còn person giữ ở 56.7 theo số làm tròn. Đối chiếu [thu3_batch.jpg](results/thu3_batch.jpg) với thu2_batch.jpg cho thấy r059.jpg và một cảnh synthetic đã đảo trái–phải, box cũng đảo theo và vẫn ôm vật thể; người không bị xoay ngược. Dù AP50 tăng, recall chung ở ngưỡng 0.25 giảm từ 57.0% xuống 54.1%, nên không diễn giải AP50 tăng là mọi vật đều được tìm thấy nhiều hơn tại ngưỡng này. Quyết định giữ lật ngang và thử thêm mosaic để đa dạng tỷ lệ, vị trí và ngữ cảnh.

Lượt thu4 chỉ thêm mosaic=0.5 vào thu3, là thử nghiệm augmentation nâng cao. AP50 thật đạt 65.2, tăng 3.0 điểm so với thu3 và 7.8 điểm so với real_only; person tăng lên 63.1, còn car giảm nhẹ từ 67.7 xuống 67.2. [thu4_batch.jpg](results/thu4_batch.jpg) xác nhận ảnh đã được ghép: có đường nối cảnh, người/xe bị cắt ở mép nhưng vẫn nhận ra được và box bám phần còn thấy trong các ô đã kiểm. Ghép ảnh tạo ngữ cảnh kém tự nhiên, do đó không mặc định nó luôn có lợi. [thu4_misses.jpg](results/thu4_misses.jpg) vẫn có box đỏ ở r028.jpg, r032.jpg và người bị che trong r024.jpg; cải thiện trung bình chưa giải quyết hết vật nhỏ, vùng tối và che khuất. Với 24 epoch, script đặt close_mosaic=5 nên mosaic chỉ được dùng trước 5 epoch cuối; fliplr vẫn hoạt động đến cuối lượt. Quyết định sau chuỗi này là ưu tiên thu4 theo AP50 thật hiện có; nếu mở rộng thử nghiệm, nên chạy thêm seed để kiểm tra độ ổn định trước khi kết luận chắc chắn.

Không dùng augmentation offline (offline={} ở cả bốn lượt), nên không tạo *_augmented.jpg; ảnh kiểm chứng là *_batch.jpg được lấy từ batch thực sự đưa vào model. Do làm tròn lên epoch đầy đủ, thu1 chạy 14 epoch với 29 batch/epoch (406 batch), còn thu2/thu3/thu4 chạy 24 epoch với 17 batch/epoch (408 batch). So sánh thu1 và thu2 còn chịu ảnh hưởng của tập ảnh và số epoch khác nhau; chênh AP50 từ một seed trên cùng 24 ảnh chưa chứng minh hiệu quả tổng quát. Chưa có thử nghiệm tách riêng tác động lọc synthetic; đây là giới hạn của chuỗi hiện tại.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.4 | 65.0 | 49.8 | 56.3 | 75.2 | 93.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 37.0 | 45.5 | 28.5 | 28.9 | 88.6 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 65.2 | 67.2 | 63.1 | 54.1 | 78.5 | 99.7 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 62.2 | 67.7 | 56.7 | 54.1 | 79.3 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.0 | 63.3 | 56.7 | 57.0 | 77.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.9 | 64.5 | 49.2 | 55.6 | 78.9 | 99.8 |

Cấu hình đã chọn: thu4, trong experiments/thu4.json. Cấu hình này dùng 30 ảnh thật và 100 ảnh synthetic, fliplr=0.5, mosaic=0.5, không augmentation offline, seed 0, imgsz=480, freeze=10 và mục tiêu 400 iterations. Tiêu chí chọn là AP50 chung cao nhất trên 24 ảnh thật. thu4 đạt 65.2, cao hơn real_only 65.2 − 57.4 = 7.8 điểm AP50. Theo số liệu đã làm tròn, car tăng 2.2 điểm và person tăng 13.3 điểm so với baseline, cho thấy cải thiện chủ yếu ở lớp person.

Tuy vậy, recall tại ngưỡng tin cậy 0.25 của thu4 là 54.1%, thấp hơn 56.3% của real_only, còn precision tăng từ 75.2% lên 78.5%. Vì AP50 tổng hợp đường precision–recall trên nhiều ngưỡng, AP50 cao hơn không đồng nghĩa recall tại một ngưỡng cố định cũng cao hơn. Khi xem results/thu4_misses.jpg, model vẫn bỏ sót xe xa và người trong vùng tối hoặc bị che; chưa thể kết luận cấu hình giải quyết mọi dạng lỗi.

Trong chuỗi đã chạy, thêm 200 synthetic chưa giúp vượt baseline, giảm còn 100 ảnh có lợi hơn, sau đó lật ngang và mosaic tiếp tục tăng AP50 thật. Kết quả ủng hộ việc kiểm tra tỷ lệ trộn cùng augmentation thay vì giả định càng nhiều synthetic càng tốt. Đây chỉ là nhận xét trong phạm vi các cấu hình và dữ liệu hiện tại; chưa tách được hết ảnh hưởng của mẫu synthetic, số epoch và ngẫu nhiên huấn luyện.

Giới hạn quan trọng là cùng 24 ảnh thật được dùng nhiều lần để so sánh và chọn cấu hình, nên 65.2 là kết quả trên tập dùng để lựa chọn, có thể lạc quan hơn khi gặp ảnh mới. Mỗi cấu hình mới chạy một seed, tập đánh giá nhỏ và bộ nhãn có AI hỗ trợ vẫn có thể còn sai sót dù đã được người học xác nhận kiểm tra lại. Chưa có kết quả trên tập chấm riêng của Coach, vì vậy chưa khẳng định mức cải thiện 7.8 điểm sẽ giữ nguyên trên tập độc lập. Bước xác minh tiếp theo là tự kiểm nhãn, chạy lại nếu có sửa, thử thêm seed và đánh giá cấu hình đã chốt trên tập riêng khi được cung cấp.
