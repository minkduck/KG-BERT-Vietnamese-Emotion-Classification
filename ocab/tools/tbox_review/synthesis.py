"""Per-question synthesis of the two expert reviews and the action taken in TBox-R (rule: an axiom is changed only when
both experts asked for a change AND agree on its content; otherwise it is kept and the disagreement is reported)."""
import sys
import pandas as pd

# action codes: CHANGE (operational change in TBox-R), DOC (documentation/gloss/SKOS change, no effect on training),
# KEEP-semantics (both asked to weaken to a necessary condition / soft pattern = semantics OCAB already uses),
# KEEP-split (one expert only), KEEP-accepted (both accepted), KEEP-condition (experts' own condition is met)
ACT = {
 "A_Anger": ("KEEP-split", "N1 chấp nhận; N2 muốn chỉ giữ Neg là điều kiện cần (thêm tín hiệu khiêu khích, quy trách nhiệm nếu mở rộng)."),
 "A_Disgust": ("KEEP-split", "N1 chấp nhận; N2 muốn giữ như mẫu mềm và tách ghê tởm thể chất/đạo đức với khinh bỉ."),
 "A_Fear": ("KEEP-split", "N1 chấp nhận; N2 muốn Dangerousness là lõi, LowPredictability chỉ tăng bằng chứng."),
 "A_Happiness": ("KEEP-semantics", "Cả hai giữ Pos ⊓ Pleasantness làm mẫu lõi và chỉ yêu cầu không coi là điều kiện đủ; bài và OCAB đã dùng E ⊑ D_E (trang thẩm định ghi nhầm ≡)."),
 "A_Sadness": ("CHANGE", "Cả hai: Loss không phải điều kiện cần (buồn do thất vọng, bất lực, cô đơn). TBox-R: Sadness ⊑ Neg ⊓ ∃app.(Loss ⊔ GoalObstruction) – mẫu của N2, phù hợp nhận xét của N1 (công thức N1 ghi '⊑ Neg ⊓ Loss' mâu thuẫn với nhận xét; theo nhận xét)."),
 "A_Surprise": ("KEEP-split", "Cả hai coi Unpredictability là lõi nhưng bất đồng về Suddenness (N1 bỏ, N2 giữ như tín hiệu mềm) → giữ nguyên, báo cáo bất đồng."),
 "A_Neutral": ("KEEP-semantics", "Cả hai giữ ¬Pos ⊓ ¬Neg như điều kiện cần và yêu cầu tách Neutral khỏi nhãn Other (xem B_Other)."),
 "B_Other": ("CHANGE", "Cả hai: Other là nhãn dư của bộ dữ liệu (trung tính, cảm xúc ngoài sáu lớp, pha trộn), không phải phần bù của sáu định nghĩa. TBox-R: Other không có định nghĩa TBox (⊤)."),
 "B_Enjoyment": ("DOC", "Cả hai: skos:closeMatch thay exactMatch; ánh xạ vận hành một-một giữ nguyên."),
 "C_Pleasantness_Pos": ("KEEP-split", "N1 chấp nhận; N2 muốn ràng buộc mềm."),
 "C_Unpleasantness_Neg": ("KEEP-split", "N1 chấp nhận; N2 muốn ràng buộc mềm."),
 "C_GoalObstruction_Neg": ("CHANGE", "Cả hai: là quan hệ mặc định, không tất yếu → bỏ khỏi TBox-R."),
 "C_Unfairness_Neg": ("CHANGE", "Cả hai: là quan hệ mặc định, không tất yếu → bỏ khỏi TBox-R."),
 "C_Dangerousness_Neg": ("CHANGE", "Cả hai: là quan hệ mặc định, không tất yếu → bỏ khỏi TBox-R."),
 "C_Loss_Neg": ("KEEP-split", "N1 chấp nhận; N2 muốn ràng buộc mềm."),
 "D_Pos_Neg": ("KEEP-condition", "Cả hai giữ nếu Pos/Neg là valence chủ đạo, đơn trị – đúng như quy ước gán nhãn ('chọn theo cảm xúc chủ đạo, tối đa một bên'; 0 câu có cả hai ở mọi bộ nhãn) → giữ, ghi rõ định nghĩa."),
 "D_Pleasantness_Unpleasantness": ("CHANGE", "Cả hai: không loại trừ ở cấp bình luận (Unpleasantness là ác cảm, không phải cực đối của Pleasantness) → bỏ khỏi TBox-R."),
 "D_LowIntensity_MediumIntensity": ("KEEP-accepted", ""),
 "D_LowIntensity_HighIntensity": ("KEEP-accepted", ""),
 "D_MediumIntensity_HighIntensity": ("KEEP-accepted", ""),
 "E_Pleasantness/gloss": ("KEEP-accepted", ""),
 "E_Pleasantness/mapping": ("KEEP-accepted", ""),
 "E_Unpleasantness/gloss": ("DOC", "Cả hai: ác cảm với chính đối tượng/hành vi, không phải tiêu cực nói chung (N2 thêm: tách khinh bỉ). Chú giải mới; nhãn hiện có giữ nguyên."),
 "E_Unpleasantness/mapping": ("KEEP-split", "N1 chấp nhận; N2: unpleasantness của crowd-enVENT rộng hơn."),
 "E_GoalObstruction/gloss": ("KEEP-split", "N2 chấp nhận; N1 muốn ghi rõ mục tiêu của người viết."),
 "E_GoalObstruction/mapping": ("KEEP-proxy", "Cả hai: goal_support đảo ngược chỉ là xấp xỉ (thiếu hỗ trợ ≠ bị cản trở) nhưng không thống nhất cách sửa → giữ, ghi là proxy."),
 "E_Unfairness/gloss": ("DOC", "Cả hai: tác nhân (người, nhóm, cơ chế) làm sai trái/bất công theo đánh giá của người viết; kết quả bất lợi đơn thuần không tính."),
 "E_Unfairness/mapping": ("CHANGE-map", "Cả hai: other_responsblt chỉ đo tác nhân, không đo bất công → TBox-R: chỉ social_norms."),
 "E_Dangerousness/gloss": ("DOC", "Cả hai: đe doạ được cảm nhận với người viết hoặc người/vật họ coi trọng; khác tính cấp bách."),
 "E_Dangerousness/mapping": ("CHANGE-map", "Cả hai không đồng ý: urgency và self_control không đo đe doạ → TBox-R: không giám sát Dangerousness bằng crowd-enVENT."),
 "E_LowPredictability/gloss": ("DOC", "Cả hai: lõi là không chắc hậu quả; 'lo' là dấu hiệu, không phải điều kiện."),
 "E_LowPredictability/mapping": ("KEEP-accepted*", "Cả hai: predict_conseq đảo ngược phù hợp khi khái niệm được định nghĩa trung tính (chú giải mới) → giữ."),
 "E_Suddenness/gloss": ("KEEP-accepted", ""),
 "E_Suddenness/mapping": ("KEEP-accepted", ""),
 "E_Unpredictability/gloss": ("KEEP-split", "N1 chấp nhận; N2 muốn nhấn vào sai lệch kỳ vọng."),
 "E_Unpredictability/mapping": ("KEEP-accepted", ""),
 "E_Loss/gloss": ("DOC", "Cả hai: mất hoặc suy giảm điều có giá trị; không nhất thiết vĩnh viễn."),
 "E_Loss/mapping": ("CHANGE-map", "Cả hai không đồng ý: goal_support và accept_conseq không đo mất mát → TBox-R: không giám sát Loss bằng crowd-enVENT."),
 "F_binarise": ("KEEP-accepted*", "Cả hai đề xuất đúng quy tắc đang dùng (4–5 → 1, 1–2 → 0, 3 → bỏ qua) và phản đối lấy trung bình các chiều khác nghĩa; TBox-R không còn chiều nào phải lấy trung bình."),
}


def main(merged, out):
    d = pd.read_csv(merged, encoding="utf-8-sig")
    key = d.item_id + d.q.map(lambda q: "" if q == "item" else "/" + q)
    d["action"] = key.map(lambda k: ACT[k][0]); d["rationale"] = key.map(lambda k: ACT[k][1])
    d.to_csv(out, index=False, encoding="utf-8-sig")
    print(pd.crosstab(d.status, d.action))


if __name__ == "__main__":
    main(*sys.argv[1:3])
