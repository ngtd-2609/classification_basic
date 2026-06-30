# BÁO CÁO GIỮA KỲ: PHÂN LOẠI VĂN BẢN TIẾNG VIỆT

**Môn học:** Xử lý Ngôn ngữ Tự nhiên (NLP)
**Đề tài:** Phân loại câu văn tiếng Việt thuộc hai chủ đề Thể thao và Công nghệ

---

## MỤC LỤC

- Chương 1. Giới thiệu đề tài
- Chương 2. Cơ sở lý thuyết
- Chương 3. Dữ liệu và phương pháp
- Chương 4. Kết quả thực nghiệm
- Chương 5. Kết luận và hướng phát triển
- Tài liệu tham khảo

---

## DANH MỤC HÌNH

- Hình 1. Phân bố số lượng mẫu theo nhãn
- Hình 2. Phân bố độ dài văn bản theo nhãn
- Hình 3. Top 20 từ/cụm từ phổ biến nhất – Thể thao
- Hình 4. Top 20 từ/cụm từ phổ biến nhất – Công nghệ
- Hình 5. So sánh Cross-Validation 5-fold trên tập train
- Hình 6. So sánh các chỉ số trên tập test
- Hình 7. Ma trận nhầm lẫn trên tập test

## DANH MỤC BẢNG

- Bảng 1. Phân bố nhãn trong tập dữ liệu
- Bảng 2. Cấu hình TfidfVectorizer
- Bảng 3. Các mô hình và tham số chính
- Bảng 4. Phân bố dữ liệu sau chia train/test
- Bảng 5. Kết quả Cross-Validation trên tập train
- Bảng 6. Kết quả đánh giá trên tập test
- Bảng 7. Phân tích các trường hợp dự đoán sai

## DANH MỤC TỪ VIẾT TẮT

| Viết tắt | Ý nghĩa |
|----------|---------|
| NLP | Natural Language Processing – Xử lý ngôn ngữ tự nhiên |
| TF-IDF | Term Frequency – Inverse Document Frequency |
| CV | Cross-Validation – Đánh giá chéo |
| SVM | Support Vector Machine – Máy vector hỗ trợ |
| LR | Logistic Regression – Hồi quy logistic |
| NB | Naive Bayes |
| TP | True Positive |
| FP | False Positive |
| FN | False Negative |
| TN | True Negative |

---

## CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI

### 1.1. Bối cảnh

Sự phát triển nhanh chóng của internet và mạng xã hội dẫn đến lượng văn bản số tăng lên liên tục. Các trang báo điện tử, diễn đàn, mạng xã hội hàng ngày tạo ra hàng triệu bài viết thuộc nhiều chủ đề khác nhau. Việc phân loại nội dung thủ công không còn khả thi khi lượng dữ liệu quá lớn. Do đó, nhu cầu xây dựng hệ thống phân loại văn bản tự động trở nên cấp thiết, đặc biệt trong lĩnh vực lọc tin tức, phân luồng nội dung và hỗ trợ tìm kiếm thông tin.

### 1.2. Lý do chọn đề tài

Phân loại văn bản là một trong những bài toán cơ bản và quan trọng nhất trong Xử lý Ngôn ngữ Tự nhiên. Đề tài lựa chọn hai chủ đề Thể thao và Công nghệ vì:

- Đây là hai lĩnh vực phổ biến trong tin tức tiếng Việt, có lượng nội dung lớn trên các trang báo điện tử.
- Hai chủ đề có nhiều từ vựng đặc trưng riêng (ví dụ: "cầu thủ", "bàn thắng" cho Thể thao; "phần mềm", "trí tuệ nhân tạo" cho Công nghệ).
- Đồng thời, hai lĩnh vực cũng có vùng giao thoa thú vị (ví dụ: công nghệ VAR trong bóng đá, thiết bị theo dõi sức khỏe vận động viên), tạo ra thử thách cho mô hình phân loại.

### 1.3. Phát biểu bài toán

- **Đầu vào:** Một câu văn bản tiếng Việt.
- **Đầu ra:** Nhãn phân loại thuộc một trong hai lớp: **Thể thao** hoặc **Công nghệ**.
- **Loại bài toán:** Phân loại nhị phân (binary classification) có giám sát (supervised learning).

### 1.4. Mục tiêu

**Mục tiêu tổng quát:** Xây dựng pipeline phân loại văn bản tiếng Việt hoàn chỉnh, từ dữ liệu thô đến dự đoán, đảm bảo quy trình thực nghiệm đúng chuẩn Machine Learning.

**Mục tiêu cụ thể:**

1. Xây dựng và kiểm tra bộ dữ liệu tiếng Việt gồm hai chủ đề Thể thao và Công nghệ.
2. Triển khai pipeline phân loại văn bản sử dụng TF-IDF kết hợp mô hình học máy truyền thống.
3. So sánh hiệu năng của Multinomial Naive Bayes, Logistic Regression và Linear SVM.
4. Đánh giá khách quan bằng cross-validation và các chỉ số Accuracy, Precision, Recall, F1-score.
5. Phân tích nguyên nhân lỗi dự đoán để hiểu rõ hạn chế của mô hình.

### 1.5. Phạm vi nghiên cứu

- Bài toán chỉ gồm hai lớp: Thể thao và Công nghệ.
- Văn bản tiếng Việt, ở dạng câu đơn lẻ.
- Dữ liệu có quy mô giới hạn, phù hợp với bài tập giữa kỳ.
- Kết quả mang tính thực nghiệm, chưa phải hệ thống triển khai thực tế quy mô lớn.
- Phương pháp sử dụng TF-IDF với các mô hình học máy truyền thống, chưa áp dụng deep learning.

### 1.6. Phương pháp thực hiện

Quy trình tổng quan:

```
Dữ liệu → Tiền xử lý → Chia train/test → TF-IDF → Huấn luyện mô hình → Đánh giá → Phân tích lỗi
```

Toàn bộ bước TF-IDF và huấn luyện được đóng gói trong `Pipeline` của scikit-learn nhằm đảm bảo không xảy ra rò rỉ dữ liệu (data leakage).

### 1.7. Cấu trúc báo cáo

Báo cáo gồm 5 chương chính:

- **Chương 1:** Giới thiệu đề tài, bài toán, mục tiêu và phạm vi.
- **Chương 2:** Cơ sở lý thuyết về NLP, TF-IDF, các mô hình phân loại và chỉ số đánh giá.
- **Chương 3:** Mô tả dữ liệu, phương pháp tiền xử lý, thiết kế thí nghiệm.
- **Chương 4:** Kết quả thực nghiệm, so sánh mô hình, phân tích lỗi.
- **Chương 5:** Kết luận và hướng phát triển.

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

### 2.1. Tổng quan về Xử lý Ngôn ngữ Tự nhiên

Xử lý Ngôn ngữ Tự nhiên (Natural Language Processing – NLP) là lĩnh vực kết hợp giữa ngôn ngữ học và khoa học máy tính, giúp máy tính hiểu, phân tích và sinh ngôn ngữ tự nhiên của con người. NLP đóng vai trò quan trọng trong nhiều ứng dụng thực tế như dịch máy, tóm tắt văn bản, phân tích cảm xúc và phân loại nội dung.

Trong đề tài này, NLP được áp dụng để tự động phân loại câu văn tiếng Việt thuộc chủ đề Thể thao hoặc Công nghệ. Cụ thể, văn bản được chuyển thành biểu diễn số (vector) bằng phương pháp TF-IDF, sau đó các mô hình học máy được sử dụng để phân loại dựa trên vector đặc trưng này.

### 2.2. Bài toán phân loại văn bản

Phân loại văn bản (text classification) là bài toán gán nhãn chủ đề cho văn bản dựa trên nội dung. Đây là bài toán phân loại có giám sát, gồm các thành phần chính:

- **Đặc trưng đầu vào:** Vector biểu diễn nội dung văn bản (ví dụ: TF-IDF vector).
- **Nhãn đầu ra:** Lớp mà văn bản thuộc về (Thể thao hoặc Công nghệ).
- **Tập huấn luyện (train set):** Dữ liệu đã gán nhãn, dùng để mô hình học các quy luật phân loại.
- **Tập kiểm tra (test set):** Dữ liệu đã gán nhãn nhưng không được dùng trong huấn luyện, dùng để đánh giá khách quan hiệu năng mô hình.

Trong đề tài này, mỗi câu được gán đúng một nhãn (single-label classification).

### 2.3. Tiền xử lý văn bản tiếng Việt

Tiền xử lý là bước chuẩn hóa văn bản trước khi đưa vào mô hình. Các bước được áp dụng trong đề tài (đúng với code thực tế):

1. **Chuyển chữ thường:** Thống nhất toàn bộ văn bản về dạng viết thường.
2. **Loại bỏ ký tự đặc biệt:** Giữ lại chữ cái tiếng Việt (có dấu) và chữ số, loại bỏ dấu câu và ký tự đặc biệt.
3. **Chuẩn hóa khoảng trắng:** Loại bỏ khoảng trắng thừa, giữ lại đúng một khoảng trắng giữa các từ.

Đề tài **không** sử dụng tách từ tiếng Việt chuyên dụng (word segmentation), loại bỏ stop word, hay stemming/lemmatization. Lý do: với bài toán 2 lớp ở mức giữa kỳ, tokenization mặc định ở mức khoảng trắng (space-based) kết hợp TF-IDF unigram+bigram đã cho kết quả đủ tốt.

### 2.4. TF-IDF

TF-IDF (Term Frequency – Inverse Document Frequency) là phương pháp biểu diễn văn bản dưới dạng vector số, cải tiến từ Bag of Words bằng cách giảm trọng số các từ xuất hiện quá phổ biến trong toàn bộ tập dữ liệu.

**Công thức:**

- **TF(t, d)** = Số lần từ *t* xuất hiện trong văn bản *d* / Tổng số từ trong *d*
- **IDF(t)** = log(Tổng số văn bản / Số văn bản chứa từ *t*)
- **TF-IDF(t, d)** = TF(t, d) × IDF(t)

**Ý nghĩa:** Từ có TF-IDF cao là từ xuất hiện nhiều trong một văn bản cụ thể nhưng hiếm trong toàn bộ tập dữ liệu, do đó có giá trị phân biệt cao. Ví dụ: từ "cầu thủ" có TF-IDF cao trong câu thể thao vì nó đặc trưng cho chủ đề đó, trong khi từ "và" có TF-IDF thấp vì xuất hiện ở mọi nơi.

**Vì sao TF-IDF phù hợp:** TF-IDF đơn giản, nhanh, không cần GPU, giải thích được (biết từ nào quan trọng), và kết hợp tốt với mô hình tuyến tính.

**Hạn chế:** TF-IDF không hiểu ngữ nghĩa sâu và ngữ cảnh. Ví dụ: "Apple" (hãng công nghệ) và "apple" (quả táo) có cùng biểu diễn TF-IDF. TF-IDF cũng không nắm bắt được thứ tự từ (ngoại trừ phần nào qua n-gram).

**N-gram:** Trong đề tài, `ngram_range=(1, 2)` kết hợp unigram (từ đơn) và bigram (cặp từ liền kề). Bigram giúp nắm bắt cụm từ có ý nghĩa như "đội tuyển", "phần mềm", "trí tuệ nhân tạo" mà unigram riêng lẻ không phản ánh được.

### 2.5. Các mô hình sử dụng

Dưới đây là ba mô hình được sử dụng trong thực nghiệm, đều thuộc nhóm mô hình tuyến tính phù hợp với dữ liệu văn bản nhiều chiều.

#### 2.5.1. Multinomial Naive Bayes

**Nguyên lý:** Dựa trên định lý Bayes với giả định các đặc trưng (từ) độc lập có điều kiện: P(lớp|văn bản) ∝ P(văn bản|lớp) × P(lớp). Với mỗi câu, tính xác suất thuộc từng lớp rồi chọn lớp có xác suất cao hơn.

**Ưu điểm:** Nhanh, đơn giản, hoạt động tốt với dữ liệu nhỏ, phù hợp với đặc trưng tần suất từ.

**Hạn chế:** Giả định độc lập giữa các từ hiếm khi đúng trong thực tế (ví dụ: "đội" và "tuyển" thường đi cùng nhau).

#### 2.5.2. Logistic Regression

**Nguyên lý:** Mô hình tuyến tính tính tổ hợp z = w₁x₁ + w₂x₂ + ... + b, đưa qua hàm sigmoid để cho ra xác suất thuộc lớp dương. Nếu xác suất > 0.5 thì gán lớp dương.

**Ưu điểm:** Dễ giải thích, có regularization (tham số C), cho xác suất dự đoán, hoạt động ổn định.

**Hạn chế:** Giả định ranh giới tuyến tính giữa các lớp.

#### 2.5.3. Linear SVM

**Nguyên lý:** Tìm siêu phẳng (hyperplane) phân tách hai lớp sao cho margin (khoảng cách từ siêu phẳng đến các điểm dữ liệu gần nhất – support vectors) là lớn nhất.

**Ưu điểm:** Margin lớn giúp mô hình tổng quát tốt. Thường mạnh với dữ liệu văn bản nhiều chiều.

**Hạn chế:** Không trực tiếp cho xác suất dự đoán. Tham số C điều chỉnh sự đánh đổi giữa margin rộng và số lỗi phân loại.

### 2.6. Các chỉ số đánh giá

Trong bài toán phân loại hai lớp Thể thao – Công nghệ, các chỉ số sau được sử dụng:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN): Tỷ lệ dự đoán đúng trên tổng số mẫu. Ví dụ: mô hình dự đoán đúng 61/64 mẫu test thì Accuracy = 95.31%.

- **Precision** = TP / (TP + FP): Trong các mẫu mô hình dự đoán là lớp đó, bao nhiêu phần trăm thực sự đúng. Ví dụ: Precision(Thể thao) = 1.00 nghĩa là tất cả câu mô hình nói "Thể thao" đều đúng là Thể thao.

- **Recall** = TP / (TP + FN): Trong tất cả mẫu thật sự thuộc lớp đó, mô hình tìm được bao nhiêu phần trăm. Ví dụ: Recall(Thể thao) = 0.91 nghĩa là mô hình bỏ sót 9% câu Thể thao.

- **F1-score** = 2 × Precision × Recall / (Precision + Recall): Trung bình điều hòa, bị kéo về phía giá trị thấp hơn.

- **Confusion Matrix:** Ma trận 2×2 thể hiện số lượng dự đoán đúng/sai cho từng lớp:

|  | Dự đoán: Công nghệ | Dự đoán: Thể thao |
|---|---|---|
| Thật: Công nghệ | True Positive (TP) | False Negative (FN) |
| Thật: Thể thao | False Positive (FP) | True Negative (TN) |

- **Macro average:** Tính metric từng lớp rồi lấy trung bình ngang nhau, đối xử công bằng với mọi lớp.
- **Weighted average:** Trung bình có trọng số theo số mẫu mỗi lớp.

Trong đề tài, dữ liệu cân bằng (50-50) nên Macro average ≈ Weighted average. Báo cáo sử dụng **Macro average** làm chỉ số chính vì nó đảm bảo cả hai lớp đều được đánh giá công bằng.

### 2.7. Overfitting và rò rỉ dữ liệu

**Overfitting** xảy ra khi mô hình học thuộc tập train nhưng dự đoán kém trên dữ liệu mới. Dấu hiệu: train accuracy rất cao nhưng test accuracy thấp hơn nhiều.

**Data leakage (rò rỉ dữ liệu)** xảy ra khi thông tin từ tập test lọt vào quá trình huấn luyện. Ví dụ: fit TF-IDF trên toàn bộ dữ liệu trước khi chia train/test → TF-IDF "biết" từ vựng của test → kết quả cao giả. Để tránh, đề tài sử dụng `Pipeline` của scikit-learn, đảm bảo TF-IDF chỉ fit trên tập train.

---

## CHƯƠNG 3. DỮ LIỆU VÀ PHƯƠNG PHÁP

### 3.1. Mô tả tập dữ liệu

Tập dữ liệu được sử dụng trong đề tài là file `du_lieu_phan_loai_v2.csv`, gồm các thông tin sau:

- **Tổng số mẫu:** 320
- **Số mẫu lớp Thể thao:** 160 (50.0%)
- **Số mẫu lớp Công nghệ:** 160 (50.0%)
- **Tên cột:** id, text, label, source_type, difficulty, notes
- **Cột chứa văn bản:** `text`
- **Cột chứa nhãn:** `label` (giá trị: `the_thao`, `cong_nghe`)

**Bảng 1. Phân bố nhãn trong tập dữ liệu**

| Nhãn | Số mẫu | Tỷ lệ |
|---|---|---|
| Thể thao | 160 | 50.0% |
| Công nghệ | 160 | 50.0% |
| **Tổng** | **320** | **100%** |

Dữ liệu được thiết kế cân bằng giữa hai lớp, giúp các chỉ số đánh giá (Accuracy, Macro F1) phản ánh chính xác hiệu năng mô hình mà không bị lệch do mất cân bằng lớp.

![Hình 1. Phân bố số lượng mẫu theo nhãn](images/phan_bo_du_lieu_v2.png)

**Ví dụ dữ liệu:**

| Nhãn | Ví dụ |
|---|---|
| Thể thao | "Đội tuyển Việt Nam vừa giành chiến thắng lịch sử tại vòng loại World Cup" |
| Công nghệ | "Ứng dụng trí tuệ nhân tạo trong y tế giúp chẩn đoán bệnh nhanh và chính xác hơn" |

### 3.2. Nguồn và cách xây dựng dữ liệu

Dữ liệu được tổng hợp phục vụ bài tập học phần, sau đó được kiểm tra và gán nhãn theo nội dung. Đây là dữ liệu synthetic (tự tạo), không phải thu thập từ nguồn báo chí thực tế. Báo cáo ghi nhận rõ hạn chế này.

Dữ liệu được thiết kế đa dạng về mức độ khó:
- **Câu dễ:** Chứa từ khóa đặc trưng rõ ràng (ví dụ: "cầu thủ", "phần mềm").
- **Câu trung bình:** Từ khóa ít trực tiếp hơn.
- **Câu khó (~12.5%):** Nằm ở vùng giao thoa giữa hai chủ đề (ví dụ: ứng dụng công nghệ trong thể thao, thể thao điện tử).

### 3.3. Tiêu chí gán nhãn

- **Thể thao:** Văn bản tập trung vào thi đấu, vận động viên, đội tuyển, giải đấu, kết quả thể thao, huấn luyện viên, sân vận động.
- **Công nghệ:** Văn bản tập trung vào thiết bị, phần mềm, AI, máy tính, Internet, nền tảng số, startup công nghệ.
- **Trường hợp giao thoa:** Khi văn bản nói về công nghệ trong bối cảnh thể thao (ví dụ: hệ thống GPS cho vận động viên), nhãn được gán dựa trên chủ thể chính của câu.

### 3.4. Kiểm tra chất lượng dữ liệu

Dữ liệu đã được kiểm tra các vấn đề sau:

- **Văn bản trống:** 0
- **Nhãn trống:** 0
- **Dòng trùng hoàn toàn:** 0
- **Dòng trùng sau chuẩn hóa:** 0
- **Nhãn viết không thống nhất:** Không có (chỉ hai giá trị `the_thao`, `cong_nghe`)

Dữ liệu sạch, không cần tạo thêm phiên bản đã làm sạch riêng.

### 3.5. Phân bố nhãn

Dữ liệu cân bằng hoàn toàn giữa hai lớp (50-50), giúp tránh vấn đề mất cân bằng lớp thường gặp trong thực tế. Với dữ liệu cân bằng, Accuracy là chỉ số có ý nghĩa và Macro average xấp xỉ Weighted average.

### 3.6. Quy trình tiền xử lý

Tiền xử lý được thực hiện đúng thứ tự trong code:

1. Chuyển chữ thường: `text.lower()`
2. Loại bỏ ký tự đặc biệt: `re.sub(r'[^a-zA-ZÀ-ỹ0-9\s]', ' ', text)` – giữ lại chữ cái tiếng Việt có dấu và chữ số
3. Chuẩn hóa khoảng trắng: `re.sub(r'\s+', ' ', text).strip()`

**Ví dụ:**

| Văn bản gốc | Văn bản sau xử lý |
|---|---|
| "Đội tuyển VN thắng 3-0!!!" | "đội tuyển vn thắng 3 0" |
| "RAM 32GB, chip M2 siêu nhanh." | "ram 32gb chip m2 siêu nhanh" |

### 3.7. Chia dữ liệu

- **Tỷ lệ:** 80% train / 20% test
- **random_state:** 42 (đảm bảo tái lập kết quả)
- **stratify:** Có (giữ tỷ lệ nhãn giống nhau giữa train và test)
- **Lý do:** Tỷ lệ 80/20 là phổ biến, đảm bảo đủ dữ liệu huấn luyện mà vẫn có tập test đủ lớn để đánh giá.

**Bảng 4. Phân bố dữ liệu sau chia train/test**

| Tập | Số mẫu | Thể thao | Công nghệ |
|---|---|---|---|
| Train | 256 | 128 | 128 |
| Test | 64 | 32 | 32 |

### 3.8. Trích xuất đặc trưng TF-IDF

**Bảng 2. Cấu hình TfidfVectorizer**

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| ngram_range | (1, 2) | Kết hợp unigram và bigram |
| max_df | 0.95 | Loại bỏ từ xuất hiện trong hơn 95% văn bản (quá phổ biến) |
| min_df | 2 | Loại bỏ từ xuất hiện ít hơn 2 văn bản (quá hiếm) |

TfidfVectorizer được đặt trong `Pipeline` cùng với classifier. Khi gọi `pipe.fit(X_train, y_train)`, TF-IDF chỉ fit (học từ vựng) trên X_train. Khi predict, TF-IDF chỉ transform mà không fit lại, đảm bảo không xảy ra data leakage.

### 3.9. Các mô hình sử dụng

**Bảng 3. Các mô hình và tham số chính**

| Mô hình | Tham số chính | Lý do chọn |
|---|---|---|
| Multinomial Naive Bayes | alpha=1.0 | Nhanh, phù hợp dữ liệu tần suất từ |
| Logistic Regression | C=1.0, max_iter=1000 | Dễ giải thích, cho xác suất, ổn định |
| Linear SVM | C=1.0, max_iter=10000 | Mạnh với dữ liệu nhiều chiều |

Cấu trúc Pipeline:

```
Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)),
    ('clf', <Classifier>)
])
```

### 3.10. Thiết kế thí nghiệm

Quy trình thực nghiệm tuân thủ đúng chuẩn Machine Learning:

1. **Chia train/test:** 80/20 với stratify, random_state=42.
2. **Cross-validation:** StratifiedKFold 5 folds chỉ trên tập train để chọn mô hình.
3. **Chọn mô hình:** Dựa trên Macro F1 trung bình từ CV (không dùng tập test).
4. **Đánh giá cuối cùng:** Tập test chỉ được sử dụng 1 lần duy nhất.

### 3.11. Phương pháp đánh giá

- Accuracy, Precision, Recall, F1-score (per-class và Macro average)
- Confusion matrix cho từng mô hình
- Cross-validation: mean ± standard deviation

---

## CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM

### 4.1. Môi trường thực nghiệm

- **Ngôn ngữ:** Python 3.10+
- **IDE:** Jupyter Notebook
- **Các thư viện chính:** scikit-learn 1.3+, pandas, numpy, matplotlib, seaborn
- **Phiên bản thư viện:** Xem file `requirements.txt`

### 4.2. Cross-Validation trên tập train

Cross-validation (5-fold, stratified) được thực hiện chỉ trên tập train (256 mẫu) để đánh giá và so sánh mô hình một cách khách quan trước khi đánh giá trên tập test.

**Bảng 5. Kết quả Cross-Validation trên tập train**

| Mô hình | Accuracy (mean ± std) | Macro F1 (mean ± std) |
|---|---|---|
| Naive Bayes | 91.42% ± 2.89% | 91.39% ± 2.91% |
| Logistic Regression | 93.36% ± 1.98% | 93.34% ± 2.00% |
| Linear SVM | 91.03% ± 3.38% | 91.01% ± 3.38% |

![Hình 5. So sánh Cross-Validation 5-fold trên tập train](images/so_sanh_cross_validation.png)

**Nhận xét:** Logistic Regression đạt Macro F1 CV cao nhất (93.34%) với độ lệch chuẩn thấp nhất (2.00%), cho thấy mô hình này ổn định nhất qua các fold. Do đó, Logistic Regression được chọn làm mô hình phù hợp nhất dựa trên kết quả CV.

### 4.3. Kết quả trên tập kiểm tra

Sau khi chọn mô hình bằng CV, toàn bộ ba mô hình được đánh giá trên tập test (64 mẫu) chỉ một lần duy nhất.

**Bảng 6. Kết quả đánh giá trên tập test**

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Dummy most_frequent | 50.00% | 25.00% | 50.00% | 33.33% |
| Naive Bayes | 95.31% | 95.36% | 95.31% | 95.31% |
| Logistic Regression | 95.31% | 95.71% | 95.31% | 95.30% |
| Linear SVM | 98.44% | 98.48% | 98.44% | 98.44% |

![Hình 6. So sánh các chỉ số trên tập test](images/so_sanh_metrics_test.png)

**Nhận xét:**

- Cả ba mô hình đều vượt xa baseline Dummy (50%), chứng tỏ mô hình thực sự học được quy luật phân loại.
- Linear SVM đạt kết quả test cao nhất (98.44%). Tuy nhiên, cần lưu ý rằng kết quả trên một lần chia test có thể dao động.
- Logistic Regression được chọn dựa trên CV vì có hiệu năng ổn định hơn qua nhiều fold (std thấp nhất). Kết quả test của LR (95.31%) cũng rất tốt.
- Kết quả cao (>95%) một phần do hai chủ đề có từ vựng đặc trưng khá rõ ràng và dữ liệu có quy mô nhỏ. Cần thận trọng khi đánh giá khả năng tổng quát hóa.

### 4.4. Lựa chọn mô hình phù hợp

Việc chọn mô hình không chỉ dựa trên Accuracy test cao nhất mà còn xét:

- **Macro F1 CV:** LR cao nhất (93.34%), ổn định nhất (std=2.00%).
- **Cân bằng Precision-Recall:** LR có Precision(Thể thao)=1.00 và Recall(Công nghệ)=1.00.
- **Khả năng giải thích:** LR cho xác suất dự đoán, dễ phân tích nguyên nhân khi sai.
- **Phù hợp quy mô dữ liệu:** Với dữ liệu nhỏ, mô hình đơn giản như LR ít rủi ro overfit hơn.

**Kết luận:** Logistic Regression là mô hình được khuyến nghị cho bài toán này.

### 4.5. Confusion Matrix

![Hình 7. Ma trận nhầm lẫn trên tập test](images/confusion_matrix_v2.png)

**Đọc confusion matrix (Logistic Regression):**

- 32 câu Công nghệ được dự đoán đúng, 0 câu bị nhầm thành Thể thao.
- 29 câu Thể thao được dự đoán đúng, 3 câu bị dự đoán nhầm thành Công nghệ.

Mô hình có xu hướng nhầm câu Thể thao thành Công nghệ, đặc biệt khi câu Thể thao chứa từ ngữ liên quan đến công nghệ.

### 4.6. Classification Report

Classification report chi tiết của Logistic Regression:

| Lớp | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Công nghệ | 0.91 | 1.00 | 0.96 | 32 |
| Thể thao | 1.00 | 0.91 | 0.95 | 32 |
| Macro avg | 0.96 | 0.95 | 0.95 | 64 |

**Giải thích:**
- **Precision Công nghệ = 0.91:** Trong các câu mô hình dự đoán là Công nghệ, 91% đúng là Công nghệ (có 3 câu Thể thao bị nhầm vào).
- **Recall Công nghệ = 1.00:** Mô hình tìm được 100% câu Công nghệ, không bỏ sót câu nào.
- **Precision Thể thao = 1.00:** Tất cả câu mô hình dự đoán Thể thao đều đúng.
- **Recall Thể thao = 0.91:** Mô hình bỏ sót 3/32 câu Thể thao (dự đoán nhầm thành Công nghệ).
- **Support:** Số mẫu thực tế của mỗi lớp trong tập test.

### 4.7. Phân tích các trường hợp dự đoán sai

**Bảng 7. Phân tích các trường hợp dự đoán sai (Logistic Regression)**

| Văn bản | Nhãn thật | Nhãn dự đoán | Phân tích nguyên nhân |
|---|---|---|---|
| "hậu vệ phải thực hiện đường tạt bóng chính xác vào vòng cấm" | Thể thao | Công nghệ | Thiếu từ khóa thể thao phổ biến, "chính xác" có thể liên tưởng đến công nghệ |
| "hệ thống theo dõi nhịp tim và quãng đường giúp vận động viên tối ưu bài tập" | Thể thao | Công nghệ | Chứa "hệ thống", "theo dõi", "tối ưu" – từ khóa công nghệ mạnh. Đây là câu giao thoa điển hình |
| "sân vận động lắp đặt hệ thống wifi tốc độ cao phục vụ khán giả" | Thể thao | Công nghệ | Chứa "hệ thống wifi", "tốc độ cao" – từ khóa công nghệ áp đảo dù ngữ cảnh là sân vận động |

**Nhóm lỗi chính:**

1. **Câu thể thao chứa từ công nghệ (chiếm đa số):** Các câu nói về ứng dụng công nghệ trong thể thao. TF-IDF chỉ đếm từ mà không hiểu ngữ cảnh "vận động viên" là chủ thể chính.
2. **Câu thiếu từ khóa đặc trưng:** Câu thể thao không chứa từ quen thuộc như "đội", "bóng", "tuyển".
3. **Hạn chế cốt lõi:** TF-IDF dựa trên thống kê từ, không hiểu ngữ nghĩa. Để xử lý tốt hơn các câu giao thoa, cần mô hình hiểu ngữ cảnh như BERT/PhoBERT.

### 4.8. Thử nghiệm dự đoán văn bản mới

Notebook có phần thử nghiệm dự đoán trên một số câu mới không nằm trong tập dữ liệu. Đây chỉ là minh họa trực quan về cách mô hình hoạt động, không phải đánh giá thay thế cho tập test.

### 4.9. Nhận xét tổng hợp

**Điểm tốt:**
- Pipeline đảm bảo không có data leakage.
- Cross-validation được thực hiện đúng chuẩn (chỉ trên train, stratified).
- Kết quả cao (>95%) cho thấy TF-IDF + mô hình tuyến tính phù hợp với bài toán 2 lớp có từ vựng đặc trưng.

**Hạn chế và lưu ý:**
- Kết quả rất cao một phần vì: dữ liệu nhỏ, hai chủ đề có từ khóa phân biệt mạnh, câu có cấu trúc rõ ràng.
- Dữ liệu synthetic chưa phản ánh đầy đủ độ đa dạng của ngôn ngữ thực tế.
- Có nguy cơ các mẫu trong dữ liệu synthetic gần giống nhau về cấu trúc câu.
- Chưa thể khẳng định mô hình hoạt động tốt trên dữ liệu ngoài (out-of-distribution).

---

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết quả đạt được

- Xây dựng thành công pipeline phân loại văn bản tiếng Việt 2 lớp, đảm bảo quy trình Machine Learning đúng chuẩn.
- Tập dữ liệu 320 câu được kiểm tra sạch (không trùng, không thiếu nhãn), cân bằng 50-50, bao gồm cả câu khó giao thoa giữa hai chủ đề.
- Logistic Regression đạt Macro F1 CV 93.34% ± 2.00% (ổn định nhất), được chọn làm mô hình chính.
- Linear SVM đạt Accuracy test 98.44% (cao nhất trên tập test).
- Pipeline sử dụng `Pipeline` của scikit-learn đảm bảo không có data leakage.
- Phân tích lỗi dự đoán cho thấy nguyên nhân chính là các câu giao thoa giữa hai chủ đề.

### 5.2. Kiến thức thu được

- Hiểu quy trình phân loại văn bản hoàn chỉnh: tiền xử lý → TF-IDF → mô hình → đánh giá.
- Tầm quan trọng của Pipeline để tránh data leakage.
- Vai trò của cross-validation trong đánh giá và chọn mô hình.
- Cách diễn giải kết quả cẩn thận, không khẳng định quá mức.

### 5.3. Hạn chế

- Dữ liệu synthetic, chưa đại diện cho văn bản thực tế.
- Quy mô dữ liệu còn nhỏ so với chuẩn NLP.
- Chỉ có hai lớp, chưa thử bài toán đa lớp.
- Chưa sử dụng tách từ tiếng Việt chuyên dụng (VnCoreNLP, Underthesea).
- TF-IDF không nắm bắt ngữ nghĩa sâu và ngữ cảnh.
- Chưa đánh giá trên dữ liệu ngoài (external validation).
- Chưa tối ưu tham số toàn diện (Grid Search, Randomized Search).

### 5.4. Hướng phát triển

1. **Thu thập dữ liệu thật** từ các trang báo điện tử (VnExpress, Tuổi Trẻ).
2. **Mở rộng số lớp:** Thêm các chủ đề như chính trị, giáo dục, y tế.
3. **Tách từ tiếng Việt:** Sử dụng VnCoreNLP hoặc Underthesea.
4. **Cross-validation nâng cao:** Grid Search hoặc Randomized Search để tối ưu tham số.
5. **Word embedding:** Thử Word2Vec, FastText thay cho TF-IDF.
6. **Mô hình Transformer:** PhoBERT hoặc các mô hình pre-trained tiếng Việt.
7. **Xây dựng giao diện:** Demo web hoặc API.
8. **Triển khai thực tế:** Xây dựng REST API phân loại văn bản.

---

## TÀI LIỆU THAM KHẢO

1. Jurafsky, D. và Martin, J. H. (2023). *Speech and Language Processing*, 3rd edition. Stanford University.
2. Scikit-learn developers. (2024). *Scikit-learn: Machine Learning in Python*. https://scikit-learn.org/stable/
3. Manning, C. D., Raghavan, P. và Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
4. Bird, S., Klein, E. và Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
5. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
6. Scikit-learn. (2024). Pipeline documentation. https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
7. Kaufman, S. et al. (2012). Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).

---

## PHỤ LỤC

### A. Cấu trúc thư mục dự án

```
output_hoan_thien/
├── du_lieu_phan_loai_v2.csv            # Dữ liệu chính thức (320 câu)
├── GK_PhanLoaiVanBan_hoan_thien.ipynb  # Notebook chính
├── build_midterm_artifacts_v2.py       # Script chạy thực nghiệm + vẽ biểu đồ
├── build_report_docx_v2.py             # Script tạo báo cáo Word
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.md  # Báo cáo (Markdown)
├── BaoCao_GiuaKy_PhanLoaiVanBan_hoan_thien.docx # Báo cáo (Word)
├── TaiLieu_OnTap_BaoVe_GiuaKy_hoan_thien.md    # Tài liệu ôn tập bảo vệ
├── requirements.txt                    # Thư viện cần cài
├── README.md                           # Giới thiệu nhanh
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

### B. Hướng dẫn chạy nhanh

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Chạy script thực nghiệm (tạo kết quả + biểu đồ)
python build_midterm_artifacts_v2.py

# 3. Tạo báo cáo Word
python build_report_docx_v2.py
```
