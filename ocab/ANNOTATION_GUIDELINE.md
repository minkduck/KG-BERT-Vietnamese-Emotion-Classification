# Annotation guideline: Vietnamese appraisal concepts on UIT-VSMEC

This guideline was used to label the 14 appraisal, valence and intensity concepts of OCAB on UIT-VSMEC comments
(Sections 6.1 and 6.2 of the manuscript). It records the instructions **as they were shown** to the annotators and to
the adjudicator. The authoritative wording is the Vietnamese text, copied verbatim from the web tools in
`tools/annotation_web/`; the English text is a translation for readers.

## 1. Items and annotators

| Set | Items | Annotated by |
|---|---|---|
| Training | 600 UIT-VSMEC training comments | LLM annotator only (silver labels, Section 6 below) |
| Test | 200 UIT-VSMEC test comments | LLM annotator; two human annotators (codes `B`, `D`; H1 and H2 in the manuscript), independently; adjudicated by a linguist (`E1`) |

The 800 comments were sampled by `build_resources.py` (`annotation_kit`, seed 2026), stratified by the original
emotion label within each split. `resources/annotation/sample_key.csv` maps `item_id` to `split` and `row_index`
(0-based row of `train_nor_811.xlsx` / `test_nor_811.xlsx` in `data/vsmec/uit-vsmec.zip`) and stores the original label.
Annotators never saw the emotion labels, the LLM labels or each other's labels; each started from a blank sheet.

## 2. General instructions (annotation tool)

> **Vietnamese (verbatim):** Đọc từng bình luận và đánh giá theo **góc nhìn của người viết**. Chọn các khái niệm bình
> luận thể hiện rõ (trực tiếp hoặc ngụ ý chắc chắn); khái niệm không chọn được tính là 0. Chỉ dùng "Không rõ" khi thật
> sự không quyết định được. Mỉa mai: gán theo ý thật của người viết. Không suy diễn từ một từ đơn lẻ.
>
> Valence: chọn theo cảm xúc chủ đạo, tối đa một bên; bình luận trung tính (hỏi thông tin, mô tả sự việc) chọn
> "Trung tính". Cường độ: nếu có cảm xúc chọn đúng một mức; nếu trung tính thì không có cường độ.

**English:** Read each comment and judge it from the **writer's point of view**. Select the concepts that the comment
expresses clearly (directly or by a certain implication); a concept that is not selected counts as 0. Use "Unsure"
(*Không rõ*) only when you really cannot decide. Sarcasm: label the writer's real meaning. Do not infer a concept from a
single word.
Valence: choose by the dominant emotion, at most one side; a neutral comment (asking for information, describing an
event) is "Neutral". Intensity: if there is an emotion, choose exactly one level; a neutral comment has no intensity.

The written guideline given to the LLM annotator (`docs/HUONG_DAN_GAN_NHAN.md`, section *Quy tắc chung*) contains
the same rules and adds two clarifications: each concept is decided independently and a comment may have several
appraisal concepts; and an example of the single-word rule ("chết" in "cười chết mất", *laughing to death*, carries
neither danger nor loss).

## 3. The 14 concepts (annotation tool, "Hướng dẫn chi tiết 14 khái niệm")

| Column | Label in the tool | Definition (verbatim) | Examples (verbatim) | English translation |
|---|---|---|---|---|
| Pleasantness | Dễ chịu | Sự việc dễ chịu, đáng mừng đối với người viết | khen ngợi, vui vì được tặng quà | The event is pleasant or welcome for the writer (praise, being given a present). |
| Unpleasantness | Ghê, tởm, khinh | Bản thân sự vật, người hay hành vi gây cảm giác ghê, tởm, bẩn, chán ghét, khinh bỉ, "ngứa mắt". Không gán chỉ vì sự việc tiêu cực: nếu khó chịu do cản trở, bất công, nguy hiểm hay mất mát thì dùng các khái niệm đó | "nhìn mà ngứa mắt", "bẩn vãi", "tởm"; nhưng "trượt rồi :(" hay "bất công" thì không | The object, person or behaviour **itself** is gross, disgusting, dirty, loathsome, contemptible or an eyesore. Not assigned merely because the event is negative: if the displeasure comes from obstruction, unfairness, danger or loss, use those concepts ("failed :(" or "unfair" do not count). |
| GoalObstruction | Cản trở mục tiêu | Sự việc cản trở mục tiêu, kế hoạch của người viết | trượt kỳ thi, bị huỷ chuyến đi | The event blocks the writer's goals or plans (failing an exam, a cancelled trip). |
| Unfairness | Bất công, sai trái | Có người khác gây ra điều sai trái, bất công, vi phạm chuẩn mực | "đánh người như thế là quá đáng" | Someone else did something wrong or unfair, or violated a norm ("hitting people like that is too much"). |
| Dangerousness | Nguy hiểm | Sự việc đe doạ an toàn, sức khoẻ của người viết hoặc người thân | tai nạn, dịch bệnh, bị doạ | The event threatens the safety or health of the writer or their family (accident, epidemic, being threatened). |
| LowPredictability | Lo về điều sắp tới | Không biết hậu quả sẽ ra sao, lo lắng về điều sắp xảy ra | "không biết mai có được nhận không" | The writer does not know how things will turn out and worries about what is coming ("don't know if I'll be accepted tomorrow"). |
| Suddenness | Đột ngột | Sự việc xảy ra đột ngột | "tự nhiên bị cắt điện" | The event happens suddenly ("the power was suddenly cut"). |
| Unpredictability | Ngoài dự đoán | Sự việc không thể lường trước, ngoài dự đoán | "không ngờ anh ấy lại làm vậy" | The event could not be foreseen ("didn't expect him to do that"). |
| Loss | Mất mát | Mất đi điều quý giá, không lấy lại được | người thân qua đời, chia tay, mất việc | Losing something valuable that cannot be recovered (death of a relative, a break-up, losing a job). |
| Pos / Neg | Tích cực / Tiêu cực | Cảm xúc chung của người viết là tích cực / tiêu cực (chọn theo cảm xúc chủ đạo) | | The writer's overall emotion is positive / negative (choose by the dominant emotion). |
| Low/Medium/HighIntensity | Yếu / Trung bình / Mạnh | Cường độ cảm xúc: "hơi buồn" là yếu; nhiều dấu chấm than, chửi thề, "phát điên" là mạnh | | Emotion intensity: "a bit sad" is low; many exclamation marks, swearing, "going crazy" is high. |

The narrow reading of Unpleasantness (intrinsic aversiveness) follows appraisal theory and the VEO-A ABox, in which only
lexical entries of the disgust group evoke Unpleasantness.

## 4. Coding in the exported files

The tools export one CSV per person (`annotator_<code>.csv`) with `item_id`, `text`, the 14 concept columns and a note
column `ghi_chu`:

* appraisal concepts: `1` selected, `0` not selected, empty = "Unsure";
* valence: Positive → `Pos=1, Neg=0`; Negative → `0, 1`; Neutral → `0, 0`; Unsure → both empty;
* intensity: one of the three columns is `1`; Neutral → all `0`; Unsure → all empty.

Empty cells are ignored in training and in evaluation.

## 5. Adjudication (adjudication tool)

> **Vietnamese (verbatim):** Hai người gán nhãn đã đánh giá độc lập 200 bình luận theo cùng hướng dẫn. Trang này chỉ
> hiện những điểm họ bất đồng. Với mỗi điểm, hãy đọc bình luận và chọn nhãn đúng theo hướng dẫn, đánh giá theo góc
> nhìn của người viết. Hai ý kiến được hiện không kèm tên người gán nhãn; bạn không cần theo ý kiến nào và có thể chọn
> phương án khác cả hai. Những điểm hai người đã đồng ý được giữ nguyên và chỉ hiện để tham khảo. […] "Không rõ" chỉ
> dùng khi thật sự không quyết định được từ văn bản.

**English:** The two annotators labelled the 200 comments independently with the same guideline. The page shows only
the units on which they disagree (an appraisal concept, the valence or the intensity of a comment). For each unit,
read the comment and choose the correct label under the guideline, from the writer's point of view. The two opinions
are shown without the annotators' names; you need not follow either and may choose a third value. Units on which the
annotators agree are kept and shown only for reference. "Unsure" is used only when the text does not allow a decision.

Result: `resources/annotation/vsmec_gold_appraisal_adjudicated.csv` (503 disputed units decided by `E1`;
`n_quyet_dinh` = number of decisions in the comment, `xong` = 1 when the comment is finished, `ghi_chu` = adjudicator's
note). `human_reference.json` documents the files.

## 6. LLM annotator (silver labels)

The LLM annotator (Claude Opus 5.5, Anthropic) labelled all 800 comments from the text alone, without access to the
emotion labels, following `docs/HUONG_DAN_GAN_NHAN.md`. Its output was written as compact codes
(`tools/llm_annotation/b01.txt`–`b08.txt`; format in `resources/annotation/llm_annotation_codes.txt`) and converted by
`tools/build_silver.py`. A second pass (`u_rev_1.txt`–`u_rev_3.txt`) re-decided Unpleasantness under the narrow reading
of Section 3 for every item first coded with Unpleasantness, after an aggregate check showed that the broad reading made
Disgust ≡ Neg ⊓ Unpleasantness true for most Anger and Sadness comments; item-level emotion labels were not consulted.
The first-pass labels are kept in `vsmec_appraisal_silver_v1_broadU.csv`.

## 7. Expert review of the TBox and curation of the ABox

* **TBox review** (`tools/annotation_web/tbox_review_template.html`): two linguists (`N1`, `N2`) independently judged
  39 questions (7 emotion definitions, dataset labels, subsumptions, disjointness, concept glosses and the crowd-enVENT
  mapping, rescaling rules) as *Agree / Needs revision / Disagree / Unsure*, could propose a revised definition, and saw
  its support on the 600 training comments only. Results: `resources/annotation/tbox_review_N1.csv`, `_N2.csv`;
  agreement and synthesis by `tools/tbox_review/agreement.py` and `synthesis.py`; TBox-R and its variants by
  `tools/tbox_review/make_tbox_r.py`. Rule: an axiom is changed only when both experts asked for a change and agree on
  its content.
* **Revised glosses.** The experts also proposed sharper glosses (`revision.glosses_v2` in
  `resources/tbox/tbox_expert*.json`, also in the OWL files). They are documentation only: all human and LLM labels
  above were produced with the original glosses of Section 3.
* **ABox curation** (`abox_curator_template.html`): a linguist (`E2`) judged each evocation confidence that training
  had changed by at least 0.05 as *accept the new value*, *keep the original* or *unsure* (counted as keep), using
  training comments only. Result: `resources/abox/abox_revisions_curated.csv`.
