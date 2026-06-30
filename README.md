# Phân loại Văn bản Tiếng Việt: Thể thao vs Công nghệ

## Mô tả

Dự án giữa kỳ môn Xử lý Ngôn ngữ Tự nhiên (NLP). Phân loại câu văn tiếng Việt thành hai lớp **Thể thao** và **Công nghệ** sử dụng TF-IDF và các mô hình học máy truyền thống.

## Dữ liệu

Dữ liệu chính thức duy nhất: `du_lieu_phan_loai_v2.csv`
- 320 câu tiếng Việt (160 Thể thao + 160 Công nghệ)
- Dữ liệu synthetic, cân bằng, đã kiểm tra sạch

## Yêu cầu

- Python 3.8+
- Các thư viện: xem `requirements.txt`

## Cài đặt

```bash
pip install -r requirements.txt
```

## Cấu trúc thư mục

```
output_hoan_thien/
├── du_lieu_phan_loai_v2.csv            # Dữ liệu chính thức (320 câu)
├── GK_PhanLoaiVanBan_hoan_thien.ipynb  # Notebook chính
├── build_midterm_artifacts_v2.py       # Script chạy thực nghiệm + vẽ biểu đồ
├── build_report_docx_v2.py             # Script tạo báo cáo Word
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md  # Báo cáo (Markdown)
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx # Báo cáo (Word)
├── TaiLieu_OnTap_BaoVe_GiuaKy_hoan_thien.md    # Tài liệu bảo vệ
├── requirements.txt                    # Thư viện cần cài
├── README.md                           # File này
├── walkthrough.md                      # Hướng dẫn chi tiết
├── ket_qua_kiem_toan_v2.json          # Kết quả kiểm toán (JSON)
├── bang_so_sanh_mo_hinh.csv           # Bảng so sánh mô hình
├── du_doan_sai.csv                    # Các dự đoán sai
├── classification_report.txt          # Classification report
├── bang_dong_bo_du_an.md              # Bảng đồng bộ dự án
└── images/                            # Biểu đồ
    ├── phan_bo_du_lieu_v2.png
    ├── phan_bo_do_dai_van_ban.png
    ├── top_tu_the_thao.png
    ├── top_tu_kinh_te.png
    ├── so_sanh_cross_validation.png
    ├── so_sanh_metrics_test.png
    └── confusion_matrix_v2.png
```

## Thứ tự chạy

1. **Cài thư viện:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Chạy script thực nghiệm** (tạo kết quả và biểu đồ):
   ```bash
   python build_midterm_artifacts_v2.py
   ```

3. **Chạy notebook** (tùy chọn, để xem chi tiết từng bước):
   - Mở `GK_PhanLoaiVanBan_hoan_thien.ipynb` trong Jupyter Notebook/Lab
   - Chọn "Restart Kernel and Run All"

4. **Tạo báo cáo Word** (tùy chọn):
   ```bash
   python build_report_docx_v2.py
   ```

Xem thêm hướng dẫn chi tiết tại [walkthrough.md](walkthrough.md).

## Phiên bản đã sử dụng

- Python 3.10+
- scikit-learn 1.3+
- pandas 2.0+
- matplotlib 3.7+
- seaborn 0.12+
- python-docx 0.8+

## Ghi chú

- Dữ liệu là **synthetic** (tự tạo), không phải thu thập từ nguồn thực tế
- `random_state=42` được sử dụng xuyên suốt để đảm bảo tái lập kết quả
- Tất cả mô hình sử dụng `Pipeline` kết hợp `TfidfVectorizer` + classifier để tránh data leakage
- Cross-validation được thực hiện **chỉ trên tập train**, tập test chỉ dùng 1 lần cuối cùng
