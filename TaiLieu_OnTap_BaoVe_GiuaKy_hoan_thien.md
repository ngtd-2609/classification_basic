# TÀI LIỆU ÔN TẬP VÀ BẢO VỆ GIỮA KỲ

**Đề tài:** Phân loại văn bản tiếng Việt - Thể thao vs Công nghệ
**Dữ liệu:** Tập dữ liệu gồm 320 câu synthetic, cân bằng 160/160 (số liệu lấy từ `du_lieu_phan_loai_v2.csv`)
**Kết quả:** CV tốt nhất Logistic Regression 93.34%, Test tốt nhất Linear SVM 98.44%

---

## 1. Tóm tắt dự án trong 30 giây

Nhóm em xây dựng bài toán phân loại câu tiếng Việt thành hai lớp Thể thao và Công nghệ. Dữ liệu gồm 320 câu tự xây dựng, cân bằng 160-160. Pipeline gồm tiền xử lý cơ bản, chia train/test 80/20 có stratify, vector hóa TF-IDF unigram+bigram trong Pipeline, huấn luyện 3 mô hình. Cross-validation trên tập train cho thấy Logistic Regression tốt nhất (Macro F1 93.34%). Trên tập test, Linear SVM đạt 98.44%, có 7 dự đoán sai chủ yếu ở câu giao thoa giữa hai chủ đề.

## 2. Các số liệu cần nhớ

| Nội dung | Giá trị |
|---|---|
| Tổng mẫu | 320 |
| Mỗi lớp | 160 |
| Train/Test | 256/64 |
| Mỗi lớp trong test | 32 |
| Từ vựng | 1164 |
| CV tốt nhất | Logistic Regression: 93.34% ± 2.00% Macro F1 |
| Test tốt nhất | Linear SVM: 98.44% Accuracy |
| Dự đoán sai | 7 câu (chủ yếu câu giao thoa) |

---

## MỨC 1. CÂU HỎI CƠ BẢN

### Câu 1: NLP là gì?

**Trả lời ngắn:** NLP (Natural Language Processing) là lĩnh vực giúp máy tính hiểu và xử lý ngôn ngữ tự nhiên của con người.

**Chi tiết:** Trong đề tài, nhóm em áp dụng NLP để máy tính tự động phân loại câu tiếng Việt thành Thể thao hoặc Công nghệ. Cụ thể, máy tính không "đọc hiểu" như con người mà chuyển văn bản thành vector số (TF-IDF) rồi dùng mô hình toán học để phân loại.

**Sai lầm thường gặp:** Nói NLP là "AI hiểu ngôn ngữ" - thực ra các mô hình TF-IDF + ML truyền thống không thực sự hiểu ngữ nghĩa, chỉ dựa trên thống kê từ.

**Câu hỏi phụ:** Vậy mô hình có thực sự "hiểu" văn bản không?

### Câu 2: Phân loại văn bản là gì?

**Trả lời ngắn:** Là bài toán gán nhãn chủ đề cho văn bản dựa trên nội dung.

**Chi tiết:** Đầu vào là một câu văn bản tiếng Việt, đầu ra là nhãn `the_thao` hoặc `cong_nghe`. Đây là bài toán binary classification. Trong code, Pipeline nhận text → TF-IDF → predict label.

**Liên hệ code:** `pipe.predict(["Đội tuyển VN thắng 3-0"])` → `the_thao`

**Sai lầm:** Nhầm classification với clustering (phân cụm không có nhãn).

### Câu 3: Đầu vào và đầu ra của bài toán?

**Trả lời:** Đầu vào là một câu văn bản tiếng Việt (string), đầu ra là nhãn `the_thao` hoặc `cong_nghe`. Pipeline chuyển text thành TF-IDF vector (sparse matrix) rồi classifier cho ra nhãn.

### Câu 4: Feature (đặc trưng) là gì trong bài này?

**Trả lời:** Feature là các giá trị TF-IDF của từng từ/cụm từ. Mỗi câu được biểu diễn bằng một vector có số chiều bằng số từ vựng. Giá trị TF-IDF cao nghĩa là từ đó quan trọng cho câu đó.

**Liên hệ:** `TfidfVectorizer(ngram_range=(1,2))` tạo feature từ unigram và bigram.

### Câu 5: TF-IDF là gì?

**Trả lời ngắn:** TF-IDF kết hợp tần suất từ (TF) và nghịch đảo tần suất văn bản (IDF) để đánh giá tầm quan trọng của từ.

**Chi tiết:** TF đo xem từ xuất hiện nhiều hay ít trong một câu. IDF giảm trọng số các từ quá phổ biến (xuất hiện ở nhiều câu). Ví dụ: từ "và" có TF cao nhưng IDF thấp (xuất hiện khắp nơi) → TF-IDF thấp. Từ "cầu thủ" chỉ xuất hiện trong câu thể thao → TF-IDF cao.

**Trong code:** `TfidfVectorizer` nằm trong `Pipeline`, chỉ fit trên `X_train`.

**Câu hỏi phụ:** Vì sao phải đặt TfidfVectorizer trong Pipeline?

### Câu 6: Accuracy là gì?

**Trả lời:** Accuracy = số dự đoán đúng / tổng số mẫu. Trong bài, Accuracy test của Linear SVM = 63/64 = 98.44%.

**Hạn chế:** Khi dữ liệu mất cân bằng (VD: 90% lớp A, 10% lớp B), mô hình đoán toàn lớp A đạt Accuracy 90% nhưng vô dụng. Trong bài dữ liệu cân bằng 50-50 nên Accuracy có ý nghĩa.

### Câu 7: Precision là gì?

**Trả lời:** Precision = TP / (TP + FP). Ví dụ Precision Thể thao = trong tất cả câu mô hình dự đoán là Thể thao, bao nhiêu câu đúng là Thể thao.

**Ví dụ cụ thể:** Logistic Regression: Precision Thể thao = 1.00, tức 100% câu dự đoán Thể thao đều đúng. Nhưng Recall = 0.91, tức bỏ sót 3 câu Thể thao.

### Câu 8: Recall là gì?

**Trả lời:** Recall = TP / (TP + FN). Trong tất cả câu thật sự là Thể thao, mô hình tìm được bao nhiêu.

**Ví dụ:** Logistic Regression Recall Thể thao = 29/32 = 0.91, bỏ sót 3 câu.

### Câu 9: F1-score là gì?

**Trả lời:** F1 = 2 × Precision × Recall / (Precision + Recall). Là trung bình điều hòa, bị kéo về phía giá trị thấp hơn. Nếu Precision=1.0 và Recall=0.5 thì F1=0.67 (không phải 0.75).

### Câu 10: Confusion matrix là gì?

**Trả lời:** Bảng 2x2 cho thấy số lượng dự đoán đúng/sai cho từng lớp.

**Đọc confusion matrix Naive Bayes:** Hàng 1 (Công nghệ thật): 31 đúng, 1 nhầm thành Thể thao. Hàng 2 (Thể thao thật): 2 nhầm thành Công nghệ, 30 đúng.

---

## MỨC 2. CÂU HỎI VỀ CODE

### Câu 11: Dữ liệu được đọc ở đâu?

**Trả lời:** `df = pd.read_csv('du_lieu_phan_loai_v2.csv', encoding='utf-8')`. Notebook đọc dữ liệu từ file CSV bên ngoài, giúp dễ cập nhật và quản lý dữ liệu.

### Câu 12: Hàm tiền xử lý làm gì?

**Trả lời:** Hàm `tien_xu_ly()` thực hiện 3 bước: (1) `text.lower()` - chữ thường, (2) `re.sub(r'[^a-zA-ZÀ-ỹ0-9\s]', ' ', text)` - loại ký tự đặc biệt giữ lại chữ và số, (3) `re.sub(r'\s+', ' ', text).strip()` - chuẩn hóa khoảng trắng.

### Câu 13: Vì sao dùng train_test_split?

**Trả lời:** Để tách dữ liệu thành tập học (train) và tập kiểm tra (test). Mô hình chỉ được nhìn tập train khi huấn luyện, tập test dùng để đánh giá cuối cùng. Nếu đánh giá trên chính dữ liệu đã học thì kết quả không đáng tin.

### Câu 14: Vì sao dùng stratify?

**Trả lời:** `stratify=y` đảm bảo tỷ lệ nhãn giữa train và test giống nhau. Nếu không stratify, có thể xảy ra test set có 40 Công nghệ và 24 Thể thao → đánh giá bị lệch. Trong bài: train 128/128, test 32/32.

### Câu 15: random_state có tác dụng gì?

**Trả lời:** `random_state=42` cố định seed cho random number generator, đảm bảo mỗi lần chạy đều cho cùng kết quả train/test split. Giúp kết quả tái lập được.

### Câu 16: Pipeline có tác dụng gì?

**Trả lời:** `Pipeline` đóng gói TfidfVectorizer + Classifier thành một đối tượng. Khi gọi `pipe.fit(X_train, y_train)`, TF-IDF chỉ fit (học từ vựng) trên X_train. Khi predict, TF-IDF chỉ transform (không fit lại). Điều này tránh data leakage.

**Nếu không dùng Pipeline:** `tfidf.fit_transform(toàn_bộ_X)` → TF-IDF học từ vựng từ cả train và test → test set không còn "mới" → kết quả cao giả.

### Câu 17: TfidfVectorizer fit trên dữ liệu nào?

**Trả lời:** Chỉ fit trên X_train (256 mẫu). Khi predict trên X_test, TF-IDF chỉ transform (áp dụng từ vựng đã học) mà không fit lại. Pipeline tự động đảm bảo điều này.

### Câu 18: classification_report trả về gì?

**Trả lời:** Trả về bảng gồm Precision, Recall, F1-score cho từng lớp, cùng Accuracy, Macro avg và Weighted avg. Ví dụ Linear SVM: Công nghệ P=0.97, R=1.00, F1=0.98; Thể thao P=1.00, R=0.97, F1=0.98.

### Câu 19: Làm sao dự đoán một câu mới?

**Trả lời:** `pipe.predict([tien_xu_ly("Đội tuyển VN thắng 3-0")])`. Pipeline tự động: (1) TF-IDF transform câu mới dựa trên từ vựng đã học, (2) classifier dự đoán. Không cần gọi từng bước riêng.

### Câu 20: Vì sao dùng ngram_range=(1,2)?

**Trả lời:** Bigram giúp nắm bắt cụm từ có ý nghĩa. VD: "đội tuyển" (bigram) mang thông tin mạnh hơn "đội" và "tuyển" riêng lẻ. "phần mềm" là cụm từ đặc trưng của Công nghệ mà unigram "phần" và "mềm" riêng lẻ không phản ánh.

---

## MỨC 3. CÂU HỎI VỀ THUẬT TOÁN

### Câu 21: Multinomial Naive Bayes hoạt động thế nào?

**Trả lời ngắn:** Dựa trên định lý Bayes: P(lớp|văn bản) ∝ P(văn bản|lớp) × P(lớp). Giả định các từ độc lập có điều kiện.

**Chi tiết:** Với mỗi câu mới, tính xác suất câu thuộc lớp Thể thao và Công nghệ, chọn lớp có xác suất cao hơn. P(từ|lớp) được ước lượng từ tần suất từ trong tập train. Alpha=1.0 là Laplace smoothing để tránh xác suất = 0 cho từ chưa gặp.

### Câu 22: Giả định độc lập có điều kiện là gì?

**Trả lời:** Naive Bayes giả định các từ trong câu xuất hiện độc lập với nhau khi biết nhãn. VD: P("đội tuyển cầu thủ"|Thể thao) = P("đội"|TT) × P("tuyển"|TT) × P("cầu"|TT) × P("thủ"|TT). Giả định này hiếm khi đúng (VD: "cầu" và "thủ" có liên quan) nhưng mô hình vẫn hoạt động tốt trong thực tế.

### Câu 23: Logistic Regression tạo xác suất thế nào?

**Trả lời:** LR tính tổ hợp tuyến tính z = w₁x₁ + w₂x₂ + ... + b, rồi đưa qua hàm sigmoid: P(y=1|x) = 1/(1+e^(-z)). Kết quả là xác suất từ 0 đến 1. Nếu P > 0.5 → dự đoán lớp 1, ngược lại lớp 0.

### Câu 24: Linear SVM tìm siêu phẳng thế nào?

**Trả lời:** SVM tìm siêu phẳng w·x + b = 0 phân tách hai lớp sao cho margin (khoảng cách từ siêu phẳng đến các điểm gần nhất - support vectors) là lớn nhất. Margin lớn → mô hình tổng quát tốt hơn.

### Câu 25: Tham số C có ý nghĩa gì?

**Trả lời:** C điều chỉnh sự đánh đổi: C lớn → mô hình cố gắng phân loại đúng mọi mẫu train (có thể overfit). C nhỏ → margin rộng hơn nhưng chấp nhận một số lỗi (regularization mạnh hơn). Trong bài dùng C=1.0 (mặc định).

### Câu 26: Vì sao TF-IDF kết hợp tốt với mô hình tuyến tính?

**Trả lời:** TF-IDF tạo vector thưa (sparse) nhiều chiều. Mô hình tuyến tính (NB, LR, SVM) hoạt động tốt trên dữ liệu nhiều chiều vì chúng không cần tính khoảng cách Euclidean (bị ảnh hưởng bởi chiều cao).

---

## MỨC 4. CÂU HỎI VỀ THÍ NGHIỆM

### Câu 27: Cross-validation là gì?

**Trả lời:** Chia tập train thành 5 fold, lần lượt dùng 4 fold để train và 1 fold để đánh giá, lặp 5 lần. Kết quả là trung bình ± độ lệch chuẩn, ổn định hơn một lần chia ngẫu nhiên.

**Trong bài:** CV chỉ trên tập train (256 mẫu). Logistic Regression: 93.34% ± 2.00%.

### Câu 28: Vì sao không dùng tập test để chọn mô hình?

**Trả lời:** Nếu chọn mô hình dựa trên test, mô hình được tối ưu cho test → kết quả test không còn khách quan. Đúng cách: chọn mô hình bằng CV trên train, test chỉ dùng 1 lần cuối.

### Câu 29: Data leakage là gì?

**Trả lời:** Thông tin từ test lọt vào quá trình huấn luyện. VD: fit TF-IDF trên toàn bộ dữ liệu trước khi chia → TF-IDF "biết" từ vựng test → kết quả cao giả.

**Trong code:** Pipeline tránh bằng cách đảm bảo TF-IDF chỉ fit trên train.

### Câu 30: Kích thước dữ liệu ảnh hưởng đến kết quả thế nào?

**Trả lời:** Với tập test 64 mẫu, sai 1 mẫu thay đổi Accuracy khoảng 1.56%. Nếu tập test chỉ có 12 mẫu, sai 1 mẫu sẽ thay đổi Accuracy tới 8.3%. Do đó, dữ liệu càng lớn thì ước lượng càng ổn định. Đây là lý do cross-validation (nhiều lần chia) cho kết quả đáng tin hơn một lần chia ngẫu nhiên.

### Câu 31: Vì sao cần Macro F1?

**Trả lời:** Macro F1 tính F1 từng lớp rồi lấy trung bình, đối xử ngang nhau với mọi lớp. Nếu dữ liệu mất cân bằng, Accuracy có thể cao nhưng Macro F1 thấp (mô hình yếu ở lớp thiểu số). Trong bài dữ liệu cân bằng nên Accuracy ≈ Macro F1.

### Câu 32: Độ lệch chuẩn CV có ý nghĩa gì?

**Trả lời:** Đo độ ổn định. LR có std=2.00% (thấp nhất) → ổn định nhất. SVM có std=3.38% → kết quả dao động nhiều hơn giữa các fold. Std thấp → mô hình ít nhạy cảm với cách chia dữ liệu.

### Câu 33: Vì sao Linear SVM có CV thấp hơn nhưng test cao hơn LR?

**Trả lời:** SVM test = 98.44% nhưng CV = 91.03% (thấp hơn LR 93.34%). Điều này xảy ra vì: (1) một lần split test có thể "dễ" hoặc "khó" hơn trung bình, (2) SVM có std CV cao hơn (3.38% vs 2.00%) → kém ổn định hơn. Do đó, chọn mô hình bằng CV đáng tin hơn một lần test.

### Câu 34: Vì sao kết quả trên 95% cần được diễn giải thận trọng?

**Trả lời:** Kết quả cao có thể do: (1) hai chủ đề có từ khóa phân biệt mạnh, (2) dữ liệu synthetic có cấu trúc rõ ràng, (3) quy mô nhỏ nên các mẫu đơn giản chiếm đa số. Không nên khẳng định mô hình "hoàn hảo" hay "áp dụng được ngay trong thực tế" dựa trên kết quả này.

---

## MỨC 5. CÂU HỎI PHẢN BIỆN

### Câu 35: Tại sao chỉ phân loại hai lớp?

**Trả lời:** Hai lớp phù hợp cho bài giữa kỳ: đủ để minh họa pipeline, đánh giá mô hình, và phân tích kết quả. Mở rộng sang multi-class cần: nhiều dữ liệu hơn, cấu trúc đánh giá phức tạp hơn (micro/macro average), và có thể gặp vấn đề class imbalance. Hướng phát triển sẽ thêm các lớp chính trị, giáo dục, y tế.

### Câu 36: Tại sao không dùng BERT hoặc PhoBERT?

**Trả lời:** BERT/PhoBERT là mô hình pre-trained mạnh nhưng: (1) cần GPU để fine-tune, (2) quá phức tạp cho bài giữa kỳ, (3) với 320 mẫu dữ liệu, mô hình truyền thống (TF-IDF + LR/SVM) đã đạt 95-98%, khó cải thiện nhiều thêm. PhoBERT phù hợp hơn khi dữ liệu lớn, nhiều lớp, và cần hiểu ngữ nghĩa sâu.

### Câu 37: Vì sao chọn TF-IDF?

**Trả lời:** TF-IDF đơn giản, nhanh, không cần GPU, giải thích được (biết từ nào quan trọng), và kết hợp tốt với mô hình tuyến tính. Với bài toán 2 lớp và dữ liệu nhỏ, TF-IDF là lựa chọn hợp lý nhất.

### Câu 38: Dữ liệu tự tạo có đáng tin cậy không?

**Trả lời:** Dữ liệu synthetic có hạn chế: có thể không đại diện cho ngôn ngữ thực tế, thiếu lỗi chính tả, viết tắt, tiếng lóng. Nhưng ưu điểm: kiểm soát được phân bố, đảm bảo không trùng, có thể tạo câu khó có chủ đích. Báo cáo ghi rõ đây là synthetic và nêu hạn chế.

### Câu 39: Mô hình có áp dụng được cho tin tức thực tế không?

**Trả lời:** Chưa nên áp dụng trực tiếp. Tin tức thực có: câu dài hơn, ngôn ngữ đa dạng hơn, lỗi chính tả, viết tắt, từ lóng, và nhiều chủ đề hơn 2. Cần thu thập dữ liệu thật, tăng kích thước, và có thể cần tách từ tiếng Việt chuyên dụng.

### Câu 40: Mô hình xử lý câu vừa có thể thao vừa có công nghệ thế nào?

**Trả lời:** Đây chính là câu khó. VD: "Hệ thống theo dõi nhịp tim giúp vận động viên tối ưu bài tập" → mô hình nhầm thành Công nghệ vì "hệ thống", "theo dõi" là từ công nghệ mạnh. TF-IDF chỉ dựa trên thống kê từ, không hiểu ngữ cảnh "vận động viên" là chủ thể chính.

### Câu 41: Nếu thêm lớp chính trị thì thay đổi gì?

**Trả lời:** (1) Thay đổi bài toán từ binary → multi-class, (2) Logistic Regression tự động xử lý multi-class (one-vs-rest), (3) Cần thêm dữ liệu lớp mới, (4) Evaluation cần thêm per-class metrics, (5) Có thể cần thêm câu giao thoa "chính trị kinh tế" hay "chính trị thể thao".

### Câu 42: Làm sao biết mô hình đang overfitting?

**Trả lời:** So sánh train accuracy và test accuracy. Nếu train rất cao nhưng test thấp → overfit. Trong bài, CV accuracy ≈ test accuracy (93% vs 95%) → không có dấu hiệu overfit rõ. Độ lệch chuẩn CV thấp cũng cho thấy mô hình ổn định.

### Câu 43: Mô hình có hiểu ngữ nghĩa thật sự không?

**Trả lời:** Không. TF-IDF + mô hình tuyến tính chỉ học thống kê từ. VD: "hệ thống wifi ở sân vận động" → mô hình thấy "hệ thống", "wifi" → dự đoán Công nghệ, dù ngữ cảnh là thể thao. Để hiểu ngữ nghĩa cần mô hình contextual như BERT.

### Câu 44: Hạn chế lớn nhất là gì?

**Trả lời:** Dữ liệu synthetic. Dù có 320 câu với câu khó, dữ liệu tự tạo không thể thay thế dữ liệu thực tế. Ngôn ngữ thực đa dạng và phức tạp hơn nhiều.

### Câu 45: Hướng phát triển hợp lý nhất?

**Trả lời:** (1) Thu thập dữ liệu thật từ VnExpress, Tuổi Trẻ, (2) Sử dụng tách từ tiếng Việt (VnCoreNLP), (3) Thử Word2Vec/PhoBERT, (4) Mở rộng nhiều lớp. Trong đó thu thập dữ liệu thật là quan trọng nhất.

---

## MỨC 6. CÂU HỎI TÌNH HUỐNG

### Câu 46: Dự đoán "Câu lạc bộ công bố doanh thu tăng mạnh nhờ bán bản quyền truyền hình"?

**Trả lời:** Đây là câu khó - nói về tài chính của CLB bóng đá. Nhãn đúng: Thể thao (vì chủ thể là CLB bóng đá). Mô hình có thể đúng vì "câu lạc bộ" là từ xuất hiện nhiều trong thể thao. Nhưng nếu không có từ "câu lạc bộ", có thể bị nhầm do "doanh thu", "bản quyền" là từ kinh tế.

### Câu 47: Dự đoán "Cuộc đua phát triển trí tuệ nhân tạo giữa các tập đoàn ngày càng nóng"?

**Trả lời:** Nhãn đúng: Công nghệ. "Cuộc đua" có thể liên tưởng đến thể thao, nhưng "trí tuệ nhân tạo", "tập đoàn" mạnh hơn → mô hình sẽ dự đoán đúng Công nghệ.

### Câu 48: Dự đoán "Giá trị hợp đồng của tiền đạo mới lên tới hàng triệu euro"?

**Trả lời:** Nhãn đúng: Thể thao. Từ "tiền đạo" là từ khóa thể thao rất mạnh. Dù có "hợp đồng", "triệu euro" (từ tài chính), mô hình sẽ dự đoán đúng nhờ "tiền đạo".

### Câu 49: Nếu câu chỉ có "Anh ấy vừa ký hợp đồng mới" thì mô hình làm gì?

**Trả lời:** Câu quá ngắn, thiếu ngữ cảnh. Mô hình sẽ dự đoán dựa trên từ "hợp đồng" và "ký" - có thể nghiêng về một trong hai lớp tùy vào tần suất từ trong tập train. Đây là hạn chế: cần ngữ cảnh đủ dài.

### Câu 50: Nếu cho câu tiếng Anh "Apple launched new iPhone" thì sao?

**Trả lời:** Mô hình được train trên tiếng Việt. TF-IDF sẽ tạo vector dựa trên từ vựng tiếng Việt. Từ tiếng Anh không có trong từ vựng → vector gần zero → dự đoán ngẫu nhiên hoặc sai. Mô hình chỉ hoạt động trên ngôn ngữ đã được huấn luyện.

---

## CÂU HỎI BỔ SUNG (51-80)

### Câu 51: Vì sao Dummy Classifier đạt 50%?

**Trả lời:** most_frequent luôn đoán lớp phổ biến nhất. Dữ liệu cân bằng 50-50 → Accuracy = 50%. Đây là baseline: mô hình phải vượt 50% mới có ý nghĩa.

### Câu 52: max_df=0.95 có tác dụng gì?

**Trả lời:** Loại bỏ từ xuất hiện trong hơn 95% văn bản (quá phổ biến, ít mang thông tin phân biệt). VD: từ "và", "của", "là".

### Câu 53: min_df=2 có tác dụng gì?

**Trả lời:** Loại bỏ từ chỉ xuất hiện 1 lần (quá hiếm, có thể là noise). Giúp giảm chiều vector và tránh overfit.

### Câu 54: alpha=1.0 trong Naive Bayes là gì?

**Trả lời:** Laplace smoothing. Cộng 1 vào đếm của mọi từ để tránh xác suất = 0 cho từ chưa gặp trong tập train. Alpha lớn → smoothing mạnh hơn.

### Câu 55: Vì sao Linear SVM tốt hơn trên test nhưng không tốt nhất trên CV?

**Trả lời:** SVM test = 98.44% nhưng CV = 91.03%. LR CV = 93.34% (tốt nhất). Điều này xảy ra vì: (1) một lần split test có thể "dễ" hoặc "khó" hơn trung bình, (2) SVM có std CV cao hơn (3.38% vs 2.00%) → kém ổn định hơn, (3) chọn mô hình bằng CV đáng tin hơn một lần test.

### Câu 56: Có nên dùng tập test để chọn mô hình không?

**Trả lời:** Không. Nếu chọn theo test, mô hình đang được "tối ưu" cho test → kết quả test không còn khách quan. CV trên train đáng tin hơn vì đánh giá trên nhiều fold.

### Câu 57: Vì sao cần kiểm tra duplicate?

**Trả lời:** Nếu có câu trùng giữa train và test, mô hình "nhìn thấy" câu test khi huấn luyện → kết quả test cao giả → data leakage. Bài này: 0 duplicate.

### Câu 58: Weighted average khác Macro average thế nào?

**Trả lời:** Macro: tính metric từng lớp, lấy trung bình ngang nhau. Weighted: trung bình theo số mẫu mỗi lớp. Khi dữ liệu cân bằng (50-50), hai giá trị gần bằng nhau.

### Câu 59: False Positive và False Negative trong bài này là gì?

**Trả lời:** Nếu xét lớp Thể thao: FP = câu Công nghệ bị dự đoán nhầm thành Thể thao. FN = câu Thể thao bị bỏ sót (dự đoán nhầm thành Công nghệ). VD: "hệ thống theo dõi nhịp tim giúp vận động viên" (Thể thao) bị đoán Công nghệ → FN cho lớp Thể thao.

### Câu 60: Vì sao không loại bỏ stopword?

**Trả lời:** Chưa chứng minh được lợi ích. TF-IDF với IDF đã giảm trọng số từ phổ biến. Với tiếng Việt, danh sách stopword chưa chuẩn hóa. Loại bỏ sai có thể mất thông tin (VD: "không" trong câu phủ định).

### Câu 61: Vì sao không dùng stemming/lemmatization tiếng Việt?

**Trả lời:** Tiếng Việt là ngôn ngữ đơn lập, không có biến đổi hình thái (inflection) như tiếng Anh. "chạy", "chạy bộ", "đang chạy" không cần stem. Stemming tiếng Việt có thể làm mất nghĩa.

### Câu 62: Nếu dữ liệu mất cân bằng thì xử lý thế nào?

**Trả lời:** (1) Dùng class_weight='balanced' trong LR/SVM, (2) Oversampling lớp thiểu số (SMOTE), (3) Undersampling lớp đa số, (4) Dùng Macro F1 thay vì Accuracy. Trong bài dữ liệu cân bằng nên không cần.

### Câu 63: Làm sao cải thiện recall của một lớp?

**Trả lời:** Nếu muốn tăng Recall Thể thao: (1) giảm ngưỡng phân loại (với LR), (2) tăng class_weight Thể thao, (3) thêm dữ liệu Thể thao đa dạng hơn. Lưu ý: tăng Recall thường giảm Precision.

### Câu 64: Tại sao DummyClassifier quan trọng?

**Trả lời:** Baseline giúp đánh giá: mô hình thực sự học được gì? Nếu mô hình chỉ nhỉnh hơn Dummy một chút → mô hình không hữu ích. Trong bài: Dummy 50%, mô hình 95%+ → cải thiện lớn, có ý nghĩa.

### Câu 65: Vì sao giữ lại số trong tiền xử lý?

**Trả lời:** Số có thể mang thông tin. VD: "RAM 32GB", "RTX 4090" → Công nghệ. "Tỷ số 3-0", "phút 89" → Thể thao. Loại bỏ số có thể mất đặc trưng quan trọng.

### Câu 66: StratifiedKFold khác KFold thế nào?

**Trả lời:** StratifiedKFold đảm bảo mỗi fold có tỷ lệ nhãn giống tập gốc. KFold thường có thể tạo fold mất cân bằng. Quan trọng khi dữ liệu không cân bằng hoặc kích thước nhỏ.

### Câu 67: Tại sao CV trên train chứ không trên toàn bộ dữ liệu?

**Trả lời:** Nếu CV trên toàn bộ → tập test tham gia vào quá trình chọn mô hình → không còn "unseen data" → kết quả test không khách quan. CV chỉ trên train đảm bảo test hoàn toàn độc lập.

### Câu 68: Có thể dùng bao nhiêu fold?

**Trả lời:** Phổ biến: 5 hoặc 10 fold. Nhiều fold hơn → ước lượng chính xác hơn nhưng tốn thời gian. Với 256 mẫu train, 5 fold (mỗi fold ~51 mẫu) là hợp lý. Leave-one-out (k=n) tốn quá nhiều thời gian.

### Câu 69: Vì sao dữ liệu cân bằng quan trọng?

**Trả lời:** Dữ liệu cân bằng (50-50) giúp Accuracy có ý nghĩa. Nếu mất cân bằng (VD: 90% lớp A), mô hình đoán toàn lớp A đạt Accuracy 90% nhưng vô dụng. Khi cân bằng, Macro avg ≈ Weighted avg, và Accuracy phản ánh đúng hiệu năng.

### Câu 70: Vì sao cần Dummy Classifier làm baseline?

**Trả lời:** Dummy most_frequent luôn đoán lớp phổ biến nhất → Accuracy = 50% (do dữ liệu cân bằng). Mô hình thực sự phải vượt xa 50% mới có giá trị. Tất cả mô hình đạt >95%, chứng tỏ học được quy luật phân loại thực sự.

### Câu 71-80: Câu hỏi tổng hợp nhanh

| STT | Câu hỏi | Trả lời tóm tắt |
|---|---|---|
| 71 | Sparse matrix là gì? | Ma trận có nhiều giá trị 0, TF-IDF tạo sparse matrix vì mỗi câu chỉ chứa một phần nhỏ từ vựng |
| 72 | max_iter=1000 trong LR là gì? | Số vòng lặp tối đa để thuật toán hội tụ, 1000 đủ cho bài này |
| 73 | Vì sao dùng make_pipeline vs Pipeline? | Pipeline cho phép đặt tên bước (dễ truy cập), make_pipeline tự đặt tên |
| 74 | Overfitting vs underfitting? | Overfit: học thuộc train, test kém. Underfit: không học được gì, cả train và test đều kém |
| 75 | Regularization là gì? | Kỹ thuật hạn chế mô hình quá phức tạp. Tham số C trong LR/SVM là regularization strength |
| 76 | Bias-variance tradeoff? | Bias cao: mô hình quá đơn giản. Variance cao: mô hình quá nhạy với dữ liệu. Cần cân bằng |
| 77 | Tại sao encode UTF-8? | Tiếng Việt có dấu, UTF-8 hỗ trợ đầy đủ ký tự Unicode. CP1258 hoặc ASCII sẽ lỗi |
| 78 | Vì sao dùng đường dẫn tương đối? | Để code chạy được trên mọi máy, không phụ thuộc thư mục cá nhân |
| 79 | Generalization là gì? | Khả năng hoạt động tốt trên dữ liệu mới chưa từng thấy |
| 80 | Out-of-distribution? | Dữ liệu khác phân phối so với train. VD: câu tiếng Anh hoặc chủ đề y tế |

---

## CHECKLIST NÓI TRƯỚC HỘI ĐỒNG

- Nói rõ dữ liệu gồm 320 câu, synthetic, cân bằng 160/160
- Train 256 mẫu, Test 64 mẫu
- Pipeline đảm bảo TF-IDF chỉ fit trên train
- CV chọn Logistic Regression (93.34%), test đánh giá 1 lần
- 7 câu bị dự đoán sai, chủ yếu ở vùng giao thoa
- Không dùng từ "hoàn hảo" hay "triển khai thực tế"
- Nêu rõ hạn chế: synthetic data, chưa tách từ tiếng Việt
- Nêu rõ kết quả cao do hai chủ đề có từ khóa phân biệt mạnh
