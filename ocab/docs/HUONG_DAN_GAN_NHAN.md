# Hướng dẫn gán nhãn khái niệm thẩm định (appraisal) cho UIT-VSMEC

Tập nhãn này dùng cho Mục 6.1 của bài (giám sát tầng khái niệm và đo F1 khái niệm tiếng Việt). Bộ tài nguyên đã có sẵn **một bộ nhãn do LLM gán** (Claude, chỉ đọc văn bản, không xem nhãn cảm xúc gốc) cho cả 800 câu – gọi là nhãn **silver**. Nhãn **gold** cần người gán nhãn độc lập (xem mục *Quy trình*).

## File

| File | Nội dung |
|---|---|
| `annotator_template.csv` | 800 bình luận (600 từ tập train, 200 từ tập test, lấy mẫu phân tầng theo nhãn cảm xúc, seed 2026). Mỗi người gán nhãn nhận một bản sao. |
| `sample_key.csv` | Khoá ghép `item_id` với tập gốc và nhãn cảm xúc gốc. **Không đưa cho người gán nhãn** để tránh thiên lệch. |
| `annotator_template_test200.csv` | Bản trống chỉ gồm 200 câu thuộc tập **test** – dùng cho phương án khuyến nghị bên dưới. |
| `annotator_C_claude.csv` | Nhãn của LLM (Claude) cho 800 câu, cùng định dạng file người gán nhãn. **Không cho người gán nhãn xem trước khi họ gán xong** (tránh hiệu ứng mỏ neo). |
| `vsmec_appraisal_silver.csv` | Cùng nhãn đó ở dạng `item_id` + 14 cột – notebook dùng khi `VN_CONCEPTS = "silver"`. |
| `vsmec_appraisal_silver_v1_broadU.csv` | Lượt gán đầu với cách hiểu Unpleasantness rộng (chỉ để đối chiếu, xem bên dưới). |
| `silver_report.json`, `silver_vs_gold_emotion.csv`, `silver_tbox_confusion.csv` | Kiểm tra nhãn silver: số nhãn dương/ô trống mỗi khái niệm; mức nhất quán giữa khái niệm silver và nhãn cảm xúc gốc qua định nghĩa TBox. |
| `llm_annotation_codes.txt` | Mã gán nhãn gốc của LLM (để tái lập). |

Mỗi người gán nhãn lưu bản đã gán thành `annotator_<tên>.csv` (ví dụ `annotator_A.csv`; giữ nguyên cột `item_id`), tải lên Kaggle thành một dataset riêng (Private), rồi chạy notebook với `JOB = "annotation_alpha"`. Notebook tính α cho **mọi cặp** file (kể cả người–Claude) trên những câu cả hai cùng gán.

## Quy trình (chọn một)

| Phương án | Công sức người | Viết trong bài |
|---|---|---|
| **A. Chỉ silver** | 0 | "nhãn appraisal tiếng Việt do LLM gán (silver)"; bỏ mọi câu về α và "gold"; F1 khái niệm gọi là "agreement with LLM silver labels". |
| **B. Khuyến nghị: silver cho train, gold cho test** | 1 người gán độc lập **200 câu test** (`annotator_template_test200.csv`, ~2–3 giờ) | Giám sát tầng khái niệm bằng silver (600 câu train); F1 khái niệm đo trên 200 câu test có nhãn người đã phân xử; báo α người–LLM. Không cần huấn luyện lại khi có nhãn người, vì F1 khái niệm được tính lại từ file dự đoán. |
| **C. Gold đầy đủ** | ≥1 người gán đủ 800 câu (~8–12 giờ) | Hai người, hoặc một người + LLM làm người gán thứ hai, phân xử → gold 800 câu; đặt `VN_CONCEPTS = "gold"` **trước** `tune`/`main`. |

## Quy tắc chung

* Đánh giá theo **góc nhìn của người viết bình luận**: người viết đánh giá sự việc họ nói tới như thế nào.
* Ghi **1** nếu bình luận thể hiện rõ (trực tiếp hoặc ngụ ý chắc chắn) khái niệm đó; ghi **0** nếu không; **để trống** nếu thật sự không quyết định được (ô trống được bỏ qua khi huấn luyện và khi tính α).
* Không suy diễn từ một từ đơn lẻ: "chết" trong "cười chết mất" không mang nghĩa nguy hiểm hay mất mát.
* Mỉa mai: gán theo ý thật của người viết, không theo nghĩa đen.
* Mỗi khái niệm được quyết định độc lập; một bình luận có thể có nhiều khái niệm appraisal.
* Cách hiểu hẹp của Unpleasantness khớp với lý thuyết appraisal (intrinsic unpleasantness) và với ABox của VEO-A (chỉ mục từ thuộc nhóm ghê/tởm gợi Unpleasantness). Với cách hiểu rộng ("mọi sự việc khó chịu"), định nghĩa Disgust ≡ Neg ⊓ Unpleasantness đúng với hầu hết câu Anger/Sadness và TBox không còn phân biệt được các cảm xúc tiêu cực (xem `silver_report.json`).

## 14 khái niệm

| Cột | Nghĩa | Ví dụ gợi ý (không phải từ khoá bắt buộc) |
|---|---|---|
| Pleasantness | Sự việc dễ chịu, đáng mừng đối với người viết | khen ngợi, vui vì được tặng quà |
| Unpleasantness | **Bản thân** sự vật, người hay hành vi gây cảm giác ghê, tởm, bẩn, chán ghét, khinh bỉ, "ngứa mắt" (phản ứng muốn tránh xa, đẩy ra). **Không** gán chỉ vì sự việc tiêu cực: nếu cái khó chịu đến từ cản trở mục tiêu, bất công, nguy hiểm hay mất mát thì dùng các khái niệm đó | "nhìn mà ngứa mắt", "bẩn vãi", "tởm", chê đồ ăn bẩn, "lũ óc chó" (khinh bỉ) – nhưng "trượt rồi :(" hay "bất công" **không** có Unpleasantness |
| GoalObstruction | Sự việc cản trở mục tiêu, kế hoạch của người viết | trượt kỳ thi, bị huỷ chuyến đi |
| Unfairness | Có người khác gây ra điều sai trái, bất công, vi phạm chuẩn mực | "đánh người như thế là quá đáng" |
| Dangerousness | Sự việc đe doạ an toàn, sức khoẻ của người viết hoặc người thân | tai nạn, dịch bệnh, bị doạ |
| LowPredictability | Không biết hậu quả sẽ ra sao, lo lắng về điều sắp xảy ra | "không biết mai có được nhận không" |
| Suddenness | Sự việc xảy ra đột ngột | "tự nhiên bị cắt điện" |
| Unpredictability | Sự việc không thể lường trước, ngoài dự đoán | "không ngờ anh ấy lại làm vậy" |
| Loss | Mất đi điều quý giá, không lấy lại được | người thân qua đời, chia tay, mất việc |
| Pos | Cảm xúc chung của người viết là tích cực | |
| Neg | Cảm xúc chung của người viết là tiêu cực | |
| LowIntensity | Cảm xúc yếu, nhẹ | "hơi buồn" |
| MediumIntensity | Cảm xúc ở mức trung bình | |
| HighIntensity | Cảm xúc rất mạnh | nhiều dấu chấm than, chửi thề, "phát điên" |

Quy tắc cho valence và cường độ:

* Pos và Neg: chọn tối đa một bên theo cảm xúc **chủ đạo**. Bình luận trung tính (hỏi thông tin, mô tả sự việc) để cả hai là 0.
* Cường độ: nếu có cảm xúc, chọn **đúng một** trong ba mức; nếu trung tính, cả ba là 0.

## Phân xử

Notebook tính α Krippendorff cho từng khái niệm (mục tiêu ≥ 0,67) và tạo `vsmec_gold_appraisal_to_adjudicate.csv` với các cột `<khái niệm>__A`, `<khái niệm>__B` (A, B ghi trong `adjudication_pair.json`; ưu tiên hai người, nếu chỉ có một người thì B là Claude). Những ô hai bên khác nhau được để trống ở cột chính; người thứ ba (hoặc cả nhóm thảo luận) điền giá trị cuối cùng, xoá các cột `__A`, `__B`, lưu thành **`vsmec_gold_appraisal_adjudicated.csv`** (cột `item_id` + 14 cột khái niệm) và tải lên Kaggle. File `vsmec_gold_appraisal_agreement_only.csv` (chỉ giữ ô trùng nhau) chỉ để tham khảo, notebook **không** coi nó là gold.

* Phương án B: có file gold (200 câu test) là đủ; giữ `VN_CONCEPTS = "silver"`, F1 khái niệm ở bảng tổng hợp tự chuyển sang tham chiếu gold.
* Phương án C: đặt `VN_CONCEPTS = "gold"` **trước** khi chạy `tune`, `main`, `curves`, `controls`, `fewshot`; đổi giữa chừng thì phải chạy lại các run UIT-VSMEC.
