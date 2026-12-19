# Streamlined Knowledge Distillation trên CIFAR-100

**Các thí nghiệm của bài làm được huấn luyện trên Kaggle.** Mã huấn luyện, notebook và báo cáo nằm trong [`kaggle/`](kaggle/). Hướng dẫn này giới thiệu các thí nghiệm tháng 10–11/2026. Mỗi liên kết notebook bên dưới mở đúng phiên bản có sẵn cấu hình của thí nghiệm đó.

Mục tiêu là huấn luyện mô hình nhỏ **ResNet20** (student) phân loại 100 lớp ảnh bằng cách học từ **ResNet56** (teacher) đã huấn luyện sẵn. Câu hỏi chính là liệu student có học tốt hơn khi tăng trọng số dành cho dự đoán của teacher trên những ảnh mà teacher phân loại đúng.

| Mục đích | Nên mở |
|---|---|
| Xem kết quả và phân tích mà không cần GPU | [Báo cáo so sánh E4, F1, F1a và F1b](kaggle/experiments/2026-11-15_f1a_f1b_branch_split.md) |
| Chạy thử từ bước đọc dữ liệu đến lưu mô hình | [Notebook E4](kaggle/experiments/e4_mdteacher_300ep_seed2022.ipynb) và [cấu hình chạy thử](#chạy-thử-với-hai-batch) |
| Tái hiện phép so sánh chính | Chạy riêng [E4](kaggle/experiments/e4_mdteacher_300ep_seed2022.ipynb) và [F1b](kaggle/experiments/f1b_kd06_correct_kd05_wrong_seed2022.ipynb) với cấu hình mặc định |

## 1. Thí nghiệm chính

Student học từ nhãn thật qua **CE** (cross-entropy), từ phân phối dự đoán của teacher qua **KD** (knowledge distillation) và từ quan hệ giữa các ảnh trong cùng batch qua **BC**. Teacher được giữ cố định. Mỗi notebook khởi tạo student mới nên có thể chạy độc lập.

Hai notebook dùng CIFAR-100, seed 2022, batch size 64, nhiệt độ KD bằng 4 và 300 epoch. Điểm khác biệt là cách phân bổ trọng số giữa CE và KD.

| Notebook | Khi teacher đúng | Khi teacher sai | Mục đích |
|---|---|---|---|
| [E4](kaggle/experiments/e4_mdteacher_300ep_seed2022.ipynb) | CE 0,5 · KD 0,5 | CE 0,5 · KD 0,5 | Làm đối chứng với trọng số cố định |
| [F1b](kaggle/experiments/f1b_kd06_correct_kd05_wrong_seed2022.ipynb) | CE 0,4 · KD 0,6 | CE 0,5 · KD 0,5 | Tăng trọng số KD khi teacher dự đoán đúng nhãn |

### Kết quả đã ghi nhận

| Thí nghiệm | Top-1 cao nhất | Top-1 epoch cuối | Trung bình 10 epoch cuối |
|---|---:|---:|---:|
| E4 | 72,11% | 71,84% | 71,92% |
| F1b | **72,60%** | **72,28%** | **72,43%** |

Ở seed 2022, F1b cao hơn E4 **0,49 điểm phần trăm** về Top-1 tốt nhất. Top-1 là tỷ lệ ảnh mà lớp có xác suất dự đoán cao nhất trùng với nhãn thật.

> Hai thí nghiệm trên dùng 50.000 ảnh train và đánh giá trên 10.000 ảnh test sau mỗi epoch. Vì checkpoint tốt nhất được chọn theo điểm test, cột đầu có thể đánh giá quá cao khả năng tổng quát hóa. Kết quả một seed cũng chưa cho biết mức cải thiện có ổn định qua nhiều lần chạy hay không.

## 2. Cách chạy trên Kaggle

1. **Tải notebook.** Mở liên kết E4 hoặc F1b ở trên, chọn **Download raw file** trên GitHub và lưu tệp `.ipynb`.
2. **Nhập vào Kaggle.** Đăng nhập [Kaggle Code](https://www.kaggle.com/code), chọn **New Notebook → File → Import Notebook** và tải tệp lên. Mã của từng thí nghiệm đã nằm trong notebook nên không cần clone repo hay chạy các script ở thư mục gốc.
3. **Gắn dữ liệu.** Chọn **Add Input**, tìm [CIFAR-100 của fedesoriano](https://www.kaggle.com/datasets/fedesoriano/cifar100) và thêm vào notebook. Kiểm tra thư mục dữ liệu có ba tệp `train`, `test` và `meta`. Đây là định dạng CIFAR-100 Python.
4. **Thiết lập môi trường.** Trong **Settings**, chọn GPU T4 và bật **Internet** để notebook tải trọng số teacher từ [MDistiller](https://github.com/megvii-research/mdistiller). Notebook tự kiểm tra mã SHA-256 của tệp tải về.
5. **Chạy notebook.** Dùng **Run All** cho lần kiểm tra nhanh. Để huấn luyện đầy đủ, giữ cấu hình mặc định và chọn **Save Version → Save & Run All**. E4 và F1b từng mất khoảng 5 giờ mỗi lượt trên T4. Thời gian thực tế phụ thuộc tài nguyên Kaggle.
6. **Xem kết quả.** Mở phiên bản đã chạy xong và chọn **Output**. Tải kết quả của từng notebook riêng vì các tệp đầu ra có cùng tên.

### Chạy thử với hai batch

Để kiểm tra nhanh E4 hoặc F1b, thêm một ô **Code** mới ở đầu notebook, trước ô nhập thư viện và khởi tạo cấu hình.

```python
import os

os.environ["EPOCHS"] = "1"
os.environ["LIMIT_TRAIN_BATCHES"] = "2"
os.environ["LIMIT_EVAL_BATCHES"] = "2"
```

Chạy từ đầu và kiểm tra xem notebook có in kết quả epoch 1 và tạo `summary.json` hay không. Lần chạy này chỉ kiểm tra hoạt động của mã. **Trước khi chạy đủ 300 epoch, xóa ô trên, khởi động lại phiên làm việc và chạy lại từ đầu** để các biến môi trường không còn giới hạn số batch.

### Đọc đầu ra của E4 và F1b

Trong phiên chạy, các tệp nằm ở `/kaggle/working/streamlined_kd/`.

| Tệp | Nội dung và cách kiểm tra |
|---|---|
| `summary.json` | Xem `config`, kết quả teacher và `best_student_top1_during_training` của student. |
| `history.csv` | Mỗi dòng tương ứng một epoch. Dùng cột `test_top1` để lấy giá trị lớn nhất, giá trị dòng cuối và trung bình 10 dòng cuối như bảng kết quả. |
| `resnet20_skd_best.pth` | Trọng số student tại epoch có Top-1 cao nhất. |
| `last_checkpoint.pt` | Trạng thái student, optimizer và lịch sử ở epoch cuối. |

Nếu notebook báo thiếu dữ liệu, kiểm tra lại đúng bộ dữ liệu và ba tên tệp ở bước 3. Nếu lỗi xảy ra khi tải teacher, kiểm tra quyền truy cập Internet của notebook. Nếu chỉ cần xem kết quả đã chạy, có thể mở các báo cáo Markdown ngay trên GitHub.

## 3. Các notebook thực nghiệm khác

Các liên kết sau trỏ đến những notebook độc lập trong [`kaggle/experiments/`](kaggle/experiments/). Có thể nhập từng tệp vào Kaggle theo các bước trên. Giữ nguyên cấu hình mặc định để tái hiện từng thí nghiệm.

| Nhóm | Notebook | Câu hỏi thực nghiệm |
|---|---|---|
| Cấu hình ban đầu | [ResNet56 → ResNet20, 240 epoch](kaggle/experiments/resnet56_resnet20_skd_ce05_kd05.ipynb) | Student học được gì khi CE và KD có cùng trọng số? |
| Chọn mẫu | [A1](kaggle/experiments/a1_per_sample_kd_mask.ipynb) · [A2](kaggle/experiments/a2_per_sample_high_confidence.ipynb) | Điều gì thay đổi khi chọn từng ảnh để tính KD theo độ tự tin của teacher? |
| Hệ số BC | [A3, BC = 0](kaggle/experiments/a3_lambda_bc0.ipynb) · [A3, BC = 2](kaggle/experiments/a3_lambda_bc2.ipynb) | Bỏ hoặc tăng ảnh hưởng của quan hệ giữa các ảnh có giúp student không? |
| Phương pháp KD | [Chuẩn hóa logits](kaggle/experiments/b_logit_standardization.ipynb) · [DKD](kaggle/experiments/c_dkd.ipynb) · [DOT](kaggle/experiments/d_dot.ipynb) | Chuẩn hóa đầu ra, tách thành phần KD hoặc thay cách tối ưu ảnh hưởng thế nào? |
| Lịch học | [E1](kaggle/experiments/e1_step80_150_200.ipynb) · [E2](kaggle/experiments/e2_lr005.ipynb) | Đổi thời điểm giảm learning rate hoặc giá trị ban đầu có cải thiện kết quả không? |
| Trọng số theo từng ảnh | [F1](kaggle/experiments/f1_teacher_correct_weight_seed2022.ipynb) · [F1a](kaggle/experiments/f1a_kd05_correct_kd04_wrong_seed2022.ipynb) · [F1c](kaggle/experiments/f1c_kd07_correct_kd05_wrong_seed2022.ipynb) | Nên tăng KD khi teacher đúng hay giảm KD khi teacher sai? |
| Kiểm tra cơ chế | [J1](kaggle/experiments/j1_const0p5384_seed2022.ipynb) · [J2](kaggle/experiments/j2_shuffled_seed2022.ipynb) | Lợi ích đến từ trọng số trung bình hay từ việc gán đúng trọng số cho từng ảnh? |
| Đổi kiến trúc | [E4](kaggle/experiments/r110r32_e4_seed2022.ipynb) · [F1b](kaggle/experiments/r110r32_f1b_seed2022.ipynb) | Kết quả có duy trì với ResNet110 → ResNet32 không? |

**Báo cáo đọc thêm** · [Hệ số BC](kaggle/experiments/2026-11-02_a3_lambda_bc_sweep.md) · [Đối chứng J1/J2](kaggle/experiments/2026-11-12_j1_j2_controls.md) · [Các biến thể L1–L4](kaggle/experiments/2026-11-27_l1_l4_new_losses.md) · [ResNet110 → ResNet32](kaggle/experiments/2026-11-26_r110_r32_f1b.md)

## 4. Nguồn tham khảo

Phần thực nghiệm Kaggle dựa trên bài báo [Streamlined Knowledge Distillation](https://openaccess.thecvf.com/content/CVPR2026/html/Jeong_Streamlined_Knowledge_Distillation_CVPR_2026_paper.html) của Hyeon-Jin Jeong, Han-Jin Lee và Seok-Hwan Choi (CVPR 2026, tr. 26646–26655), [mã nguồn của tác giả](https://github.com/HyunJunSik/Streamlined_Knowledge_Distillation) và [MDistiller](https://github.com/megvii-research/mdistiller).

Các thư mục [CIFAR-100](CIFAR-100/), [ImageNet](ImageNet/) và [ViT](ViT/) chứa mã nền của dự án gốc. [README trước khi biên soạn hướng dẫn Kaggle](https://github.com/trananhkiet/StreamLined/blob/4388fb8ab1d7099a0adebfbae23e818414d8440b/README.md) lưu hướng dẫn chạy mã nền và thông tin trích dẫn.
