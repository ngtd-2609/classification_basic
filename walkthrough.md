# HƯỚNG DẪN CHI TIẾT DỰ ÁN PHÂN LOẠI VĂN BẢN

## 1. Mục đích của tài liệu

Tài liệu này hướng dẫn chi tiết cách hiểu, chạy, kiểm tra và trình bày dự án phân loại văn bản tiếng Việt. Dành cho sinh viên cần:
- Hiểu toàn bộ dự án từ đầu đến cuối
- Biết chức năng của từng file
- Biết thứ tự chạy đúng
- Biết cách kiểm tra kết quả
- Biết xử lý lỗi cơ bản
- Chuẩn bị trình bày khi bảo vệ giữa kỳ

## 2. Tổng quan dự án

- **Đề tài:** Phân loại câu văn tiếng Việt thành hai lớp Thể thao và Công nghệ
- **Đầu vào:** Một câu văn bản tiếng Việt
- **Đầu ra:** Nhãn `the_thao` hoặc `cong_nghe`
- **Phương pháp:** TF-IDF + các mô hình học máy truyền thống (Naive Bayes, Logistic Regression, Linear SVM)
- **Kết quả:** Logistic Regression đạt CV Macro F1 93.34%, Linear SVM đạt Test Accuracy 98.44%

## 3. Cấu trúc thư mục

```
output_hoan_thien/
├── du_lieu_phan_loai_v2.csv
├── GK_PhanLoaiVanBan_hoan_thien.ipynb
├── build_midterm_artifacts_v2.py
├── build_report_docx_v2.py
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx
├── TaiLieu_OnTap_BaoVe_GiuaKy_hoan_thien.md
├── requirements.txt
├── README.md
├── walkthrough.md
├── ket_qua_kiem_toan_v2.json
├── bang_so_sanh_mo_hinh.csv
├── du_doan_sai.csv
├── classification_report.txt
├── bang_dong_bo_du_an.md
└── images/
    ├── phan_bo_du_lieu_v2.png
    ├── phan_bo_do_dai_van_ban.png
    ├── top_tu_the_thao.png
    ├── top_tu_kinh_te.png
    ├── so_sanh_cross_validation.png
    ├── so_sanh_metrics_test.png
    └── confusion_matrix_v2.png
```

### Giải thích từng file

**`du_lieu_phan_loai_v2.csv`** – Dữ liệu chính thức duy nhất. 320 câu (160 Thể thao + 160 Công nghệ). Cột: id, text, label, source_type, difficulty, notes. Không chỉnh sửa tùy tiện.

**`GK_PhanLoaiVanBan_hoan_thien.ipynb`** – Notebook chính, chứa toàn bộ pipeline. Các phần: import → đọc CSV → khám phá → tiền xử lý → chia dữ liệu → TF-IDF → huấn luyện → đánh giá → phân tích lỗi → dự đoán câu mới → kết luận.

**`build_midterm_artifacts_v2.py`** – Script Python chạy toàn bộ pipeline, xuất 7 biểu đồ + JSON + CSV kết quả. Đầu vào: `du_lieu_phan_loai_v2.csv`. Đầu ra: tất cả file trong `images/`, `ket_qua_kiem_toan_v2.json`, `bang_so_sanh_mo_hinh.csv`, `du_doan_sai.csv`, `classification_report.txt`.

**`build_report_docx_v2.py`** – Script tạo báo cáo Word từ file Markdown. Đầu vào: `BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md`. Đầu ra: `BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx`.

**`BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md`** – Nguồn nội dung chính của báo cáo. 5 chương: Giới thiệu, Lý thuyết, Dữ liệu, Kết quả, Kết luận. Chỉnh sửa file này rồi chạy `build_report_docx_v2.py` để tạo Word.

**`BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx`** – Báo cáo Word, được sinh từ file Markdown. Không nên chỉnh trực tiếp mà sửa file `.md` rồi tạo lại.

**`TaiLieu_OnTap_BaoVe_GiuaKy_hoan_thien.md`** – Tài liệu ôn tập bảo vệ gồm 80 câu hỏi-đáp ở 6 mức độ. Phải đồng bộ với báo cáo và code.

**`ket_qua_kiem_toan_v2.json`** – Kết quả chi tiết (JSON): thống kê dữ liệu, CV results, test results, error analysis. Dùng để xác minh số liệu trong báo cáo.

**`bang_so_sanh_mo_hinh.csv`** – Bảng so sánh 3 mô hình (CV + test). Được sinh từ `build_midterm_artifacts_v2.py`.

**`du_doan_sai.csv`** – Danh sách 7 dự đoán sai, gồm: mo_hinh, van_ban, nhan_that, nhan_du_doan.

**`classification_report.txt`** – Classification report của 3 mô hình.

**`bang_dong_bo_du_an.md`** – Bảng kiểm tra tính nhất quán giữa các file.

**`README.md`** – Giới thiệu nhanh dự án, cách cài đặt và chạy.

**`requirements.txt`** – Danh sách thư viện cần cài: pandas, numpy, scikit-learn, matplotlib, seaborn, python-docx.

**`images/`** – 7 biểu đồ được sinh tự động từ script. Không chỉnh sửa thủ công.

## 4. Luồng hoạt động

```
du_lieu_phan_loai_v2.csv
    → build_midterm_artifacts_v2.py (hoặc Notebook)
        → Tiền xử lý → Chia train/test → TF-IDF → Huấn luyện → Đánh giá
            → images/*.png (7 biểu đồ)
            → ket_qua_kiem_toan_v2.json
            → bang_so_sanh_mo_hinh.csv
            → du_doan_sai.csv
            → classification_report.txt
    → BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md (cập nhật số liệu)
        → build_report_docx_v2.py
            → BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx
```

## 5. Chuẩn bị môi trường

### Windows

```powershell
# Kiểm tra Python
python --version  # Cần Python 3.8+

# Tạo môi trường ảo (khuyến nghị)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Cài thư viện
pip install -r requirements.txt

# Kiểm tra thư viện
python -c "import sklearn; print(sklearn.__version__)"
```

### Google Colab

Upload toàn bộ thư mục lên Colab hoặc Google Drive, rồi mount drive. Các thư viện chính đã có sẵn trên Colab.

## 6. Thứ tự chạy chuẩn

### Bước 1. Kiểm tra cấu trúc thư mục

**Mục đích:** Đảm bảo đủ file cần thiết.

```powershell
dir  # Kiểm tra có du_lieu_phan_loai_v2.csv
```

**Kết quả mong đợi:** Có `du_lieu_phan_loai_v2.csv` và các file khác.

### Bước 2. Cài thư viện

```powershell
pip install -r requirements.txt
```

**Lỗi thường gặp:** `ModuleNotFoundError` → cài thiếu thư viện. Chạy lại `pip install`.

### Bước 3. Chạy script thực nghiệm

```powershell
python build_midterm_artifacts_v2.py
```

**Kết quả mong đợi:** Xuất 7 biểu đồ, 4 file kết quả, in ra Accuracy/F1 của 3 mô hình.

**Lỗi thường gặp:**
- `FileNotFoundError: du_lieu_phan_loai_v2.csv` → chạy sai thư mục, cần `cd` vào `output_hoan_thien`
- `UnicodeEncodeError` trên Windows → thêm `$env:PYTHONIOENCODING='utf-8'` trước lệnh

### Bước 4. Kiểm tra file kết quả

```powershell
# Kiểm tra biểu đồ
dir images\

# Kiểm tra CSV
type bang_so_sanh_mo_hinh.csv
type du_doan_sai.csv
```

### Bước 5. Chạy Notebook (tùy chọn)

```powershell
jupyter notebook GK_PhanLoaiVanBan_hoan_thien.ipynb
```

Chọn **Restart Kernel and Run All**.

### Bước 6. Tạo báo cáo Word

```powershell
python build_report_docx_v2.py
```

**Kết quả mong đợi:** File `.docx` được tạo, khoảng 200+ KB.

### Bước 7. Kiểm tra cuối

- Mở file Word, kiểm tra font, hình, bảng
- Kiểm tra số liệu trong báo cáo khớp với `ket_qua_kiem_toan_v2.json`
- Kiểm tra hình ảnh hiển thị đúng trong Word

## 7. Cách đọc kết quả

- **Accuracy cao (>95%):** Mô hình dự đoán đúng phần lớn, nhưng cần thận trọng vì dữ liệu nhỏ và từ khóa phân biệt mạnh.
- **Precision vs Recall:** Precision cao = ít nhầm, Recall cao = ít bỏ sót. Cần cân bằng cả hai.
- **F1-score:** Trung bình điều hòa, tốt khi cần cân bằng Precision-Recall.
- **Confusion Matrix:** Đọc theo hàng (nhãn thật) và cột (nhãn dự đoán). Đường chéo chính = dự đoán đúng.
- **Support:** Số mẫu thực tế mỗi lớp trong tập test.

## 8. Cách phân tích dự đoán sai

Đọc `du_doan_sai.csv`. Phân loại nguyên nhân:

1. **Từ khóa gây nhiễu:** Câu Thể thao chứa từ công nghệ mạnh ("hệ thống", "wifi")
2. **Nội dung giao thoa:** Công nghệ trong thể thao (GPS, VAR, theo dõi nhịp tim)
3. **Câu thiếu từ đặc trưng:** Không có từ nhận diện rõ ràng
4. **TF-IDF không hiểu ngữ cảnh:** Chỉ đếm từ, không biết "vận động viên" là chủ thể chính

## 9. Cách cập nhật dữ liệu đúng quy trình

1. Sao lưu `du_lieu_phan_loai_v2.csv`
2. Thêm câu mới (giữ format: id, text, label, source_type, difficulty, notes)
3. Kiểm tra nhãn đúng, không trùng
4. Chạy lại `build_midterm_artifacts_v2.py`
5. Kiểm tra kết quả mới
6. Cập nhật số liệu trong báo cáo Markdown
7. Chạy `build_report_docx_v2.py` tạo lại Word
8. Kiểm tra đồng bộ toàn bộ

## 10. Cách tạo lại báo cáo Word

```powershell
python build_report_docx_v2.py
```

- **File nguồn:** `BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md`
- **File đầu ra:** `BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx`
- **Lỗi thiếu ảnh:** Kiểm tra thư mục `images/` có đủ 7 file PNG
- **Lỗi tiếng Việt:** Đảm bảo file Markdown lưu UTF-8

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách kiểm tra | Cách khắc phục |
|-----|-------------|---------------|----------------|
| FileNotFoundError | Chạy sai thư mục | `dir` kiểm tra file | `cd output_hoan_thien` |
| ModuleNotFoundError | Thiếu thư viện | `pip list` | `pip install -r requirements.txt` |
| UnicodeEncodeError | Encoding Windows | Kiểm tra terminal | `$env:PYTHONIOENCODING='utf-8'` |
| Sai tên cột | CSV bị sửa | Mở CSV kiểm tra | Khôi phục file gốc |
| Biểu đồ không xuất hiện | Thiếu matplotlib | `pip list` | `pip install matplotlib` |
| Hình không vào Word | Đường dẫn sai | Kiểm tra `images/` | Chạy lại script tạo biểu đồ |
| Kết quả không khớp | Chưa chạy lại | So sánh với JSON | Chạy lại `build_midterm_artifacts_v2.py` |
| Notebook lỗi kernel | Sai môi trường | Kiểm tra kernel | Chọn đúng Python environment |

## 12. Checklist trước khi nộp

- [ ] Notebook chạy từ đầu đến cuối (Restart Kernel and Run All)
- [ ] Tổng số mẫu = 320 (lấy từ dữ liệu thật)
- [ ] Bảng kết quả khớp với Notebook
- [ ] Báo cáo Markdown khớp kết quả
- [ ] Word được tạo từ Markdown mới nhất
- [ ] Hình ảnh hiển thị đầy đủ (7 file PNG)
- [ ] README và walkthrough đồng nhất
- [ ] Tài liệu bảo vệ đồng nhất với kết quả
- [ ] Không có đường dẫn tuyệt đối
- [ ] requirements.txt đầy đủ
- [ ] Tên file rõ ràng, thống nhất
- [ ] Có thể mở và chạy trên máy khác

## 13. Kịch bản trình bày khi bảo vệ

1. **Giới thiệu bài toán (1 phút):** Phân loại câu tiếng Việt → Thể thao hoặc Công nghệ, lý do chọn đề tài
2. **Giới thiệu dữ liệu (1 phút):** 320 câu, cân bằng 160/160, synthetic, có câu khó giao thoa
3. **Giải thích tiền xử lý (1 phút):** Chữ thường → loại ký tự đặc biệt → chuẩn hóa khoảng trắng
4. **Giải thích TF-IDF (2 phút):** TF × IDF, unigram+bigram, tại sao trong Pipeline
5. **Giới thiệu mô hình (1 phút):** NB, LR, SVM – nguyên lý ngắn gọn
6. **Trình bày kết quả (2 phút):** CV → chọn LR, test → bảng so sánh, confusion matrix
7. **Phân tích dự đoán sai (1 phút):** 7 câu sai, nguyên nhân giao thoa
8. **Nêu hạn chế (30 giây):** Synthetic data, TF-IDF không hiểu ngữ nghĩa, chưa tách từ
9. **Hướng phát triển (30 giây):** Dữ liệu thật, PhoBERT, nhiều lớp

## 14. Câu hỏi bảo vệ thường gặp

| Câu hỏi | Trả lời ngắn |
|---------|-------------|
| Vì sao chọn TF-IDF? | Đơn giản, nhanh, không cần GPU, phù hợp bài giữa kỳ |
| Vì sao cần chia train/test? | Đánh giá khách quan trên dữ liệu chưa thấy |
| Vì sao dùng stratify? | Giữ tỷ lệ nhãn giống nhau giữa train và test |
| Precision khác Recall thế nào? | Precision = ít nhầm, Recall = ít bỏ sót |
| Accuracy cao chưa chắc mô hình tốt? | Khi dữ liệu mất cân bằng, đoán toàn 1 lớp vẫn cao |
| Mô hình nhầm câu này vì sao? | Do TF-IDF chỉ đếm từ, câu giao thoa có từ khóa lẫn |
| Có xảy ra overfitting không? | CV ≈ test, std thấp → không có dấu hiệu rõ |
| Dữ liệu có cân bằng không? | Có, 160-160, nên Accuracy có ý nghĩa |
| Vì sao chưa dùng PhoBERT? | Quá phức tạp cho giữa kỳ, cần GPU, TF-IDF đã đủ tốt |
| Cải thiện mô hình thế nào? | Dữ liệu thật, tách từ TV, thử embedding/BERT |

## 15. Quy tắc duy trì dự án

- Không sửa số liệu trực tiếp trong báo cáo → sửa code/dữ liệu rồi chạy lại
- Không chỉnh bảng kết quả bằng tay → dùng script tạo tự động
- Không thay đổi CSV mà không chạy lại mô hình
- Không thêm hình vào báo cáo mà không ghi nguồn sinh
- Đảm bảo mọi số liệu đều truy ngược được đến `ket_qua_kiem_toan_v2.json`
