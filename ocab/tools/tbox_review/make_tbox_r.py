"""Write the expert-revised TBox (TBox-R) and its component variants next to tbox/tbox.json."""
import copy, json, sys

src, outdir = sys.argv[1], sys.argv[2]
v1 = json.load(open(src, encoding="utf-8"))

SAD = ["and", ["C", "Neg"], ["or", ["C", "Loss"], ["C", "GoalObstruction"]]]
DROP_SUB = {("GoalObstruction", "Neg"), ("Unfairness", "Neg"), ("Dangerousness", "Neg")}
DROP_DIS = {("Pleasantness", "Unpleasantness")}
GLOSS = {
 "Unpleasantness": {"en": "the object, person or behaviour itself is aversive to the writer (revulsion, physical or moral disgust); an event that is merely negative does not count",
                    "vi": "Bản thân đối tượng, người hay hành vi gây ác cảm cho người viết (ghê, tởm, ghê tởm thể chất hoặc đạo đức); sự việc chỉ đơn thuần tiêu cực thì không tính"},
 "Unfairness": {"en": "the writer judges that an agent (person, group or institution) acted wrongly or unfairly or violated a right or norm; an adverse outcome alone does not count",
                "vi": "Người viết đánh giá một tác nhân (người, nhóm hay cơ chế) đã làm sai trái, bất công hoặc vi phạm quyền/chuẩn mực; kết quả bất lợi đơn thuần không tính"},
 "Dangerousness": {"en": "the writer perceives a threat to themselves or to people or things they value (safety, health, wellbeing); urgency alone does not count",
                   "vi": "Người viết cảm nhận mối đe doạ với bản thân hoặc người, vật họ coi trọng (an toàn, sức khoẻ, đời sống); tính cấp bách đơn thuần không tính"},
 "LowPredictability": {"en": "the writer is uncertain how the consequences will unfold; worry is a frequent cue but not required",
                       "vi": "Người viết không chắc hậu quả, diễn biến sắp tới sẽ ra sao; lo lắng là dấu hiệu thường gặp nhưng không bắt buộc"},
 "Loss": {"en": "the writer has lost, or sees diminished, a person, relationship, opportunity, possession or state they value; the loss need not be permanent",
          "vi": "Người viết mất hoặc bị suy giảm người, mối quan hệ, cơ hội, tài sản hay trạng thái có giá trị; không nhất thiết vĩnh viễn"},
 "Pos/Neg": {"en": "dominant valence of the writer, single-valued (at most one of Pos, Neg), as in the annotation guideline",
             "vi": "valence chủ đạo của người viết, đơn trị (tối đa một trong Pos, Neg), như hướng dẫn gán nhãn"},
}


def revise(t, defs=True, axioms=True, cmap=True, tag="R", sadness=None, other=None):
    """defs switches both definition changes; sadness / other override them one by one (component variants)."""
    t = copy.deepcopy(t)
    changes = []
    sadness = defs if sadness is None else sadness
    other = defs if other is None else other
    if sadness:
        t["definitions"]["Sadness"] = SAD
        changes += ["Sadness ⊑ Neg ⊓ ∃app.(Loss ⊔ GoalObstruction) (was Neg ⊓ ∃app.Loss)"]
    if other:
        t["dataset_labels"]["uit-vsmec"]["formulas"]["Other"] = ["top"]
        changes += ["UIT-VSMEC Other: no TBox definition (⊤); was the fuzzy complement of the six emotion definitions"]
    if axioms:
        t["subsumptions"] = [s for s in t["subsumptions"] if tuple(s) not in DROP_SUB]
        t["disjointness"] = [s for s in t["disjointness"] if tuple(s) not in DROP_DIS]
        changes += ["removed GoalObstruction ⊑ Neg, Unfairness ⊑ Neg, Dangerousness ⊑ Neg (defaults, not axioms)",
                    "removed Pleasantness ⊓ Unpleasantness ⊑ ⊥"]
    if cmap:
        am = t["dataset_labels"]["crowd-envent"]["appraisal_map"]
        am["Unfairness"] = [["social_norms", 1]]
        am["Dangerousness"] = []
        am["Loss"] = []
        t["dataset_labels"]["crowd-envent"]["note"] = ("Expert-revised correspondence (TBox-R). A rating r in 1..5 is binarised as r>=4 -> 1, "
            "r<=2 -> 0, 3 -> masked; reversed dimensions use 6-r. Dangerousness and Loss have no crowd-enVENT dimension "
            "(masked); Unfairness uses social_norms only; GoalObstruction (goal_support reversed) is a proxy.")
        changes += ["crowd-enVENT: Unfairness ← social_norms only; Dangerousness and Loss not mapped (masked)"]
    t["revision"] = {"name": f"TBox-{tag}", "base": "VEO-A TBox as used in the main experiments (tbox.json)", "date": "2026-12-10",
                     "source": ["annotation/tbox_review_N1.csv", "annotation/tbox_review_N2.csv", "annotation/tbox_review_synthesis.csv"],
                     "rule": "change an axiom only when both experts asked for a change and agree on its content",
                     "changes": changes,
                     "documentation_only": ["Enjoyment skos:closeMatch Happiness (was skos:exactMatch); the operational one-to-one label mapping is kept",
                                            "revised glosses (see glosses_v2); the existing human and LLM annotations used the original glosses",
                                            "Pos ⊓ Neg ⊑ ⊥ kept: both experts accept it for a single-valued dominant valence, which is how valence was annotated"],
                     "glosses_v2": GLOSS}
    return t


# lib 4.5.1: one-change components (the 10/12 session showed that TBox-R weakens the concept layer of OCAB-large; these
# variants locate the cause) and TBox-R with the original residual definition of Other kept.
variants = {"tbox_expert.json": revise(v1),
            "tbox_expert_other.json": revise(v1, defs=False, axioms=False, cmap=False, other=True, tag="R-other"),
            "tbox_expert_sadness.json": revise(v1, defs=False, axioms=False, cmap=False, sadness=True, tag="R-sadness"),
            "tbox_expert_axioms.json": revise(v1, defs=False, cmap=False, tag="R-ax"),
            "tbox_expert_keepother.json": revise(v1, other=False, tag="R-keep-other")}
for name, t in variants.items():
    json.dump(t, open(f"{outdir}/{name}", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(name, len(t["subsumptions"]), "subs", len(t["disjointness"]), "disj | Sadness", t["definitions"]["Sadness"],
          "| Other", t["dataset_labels"]["uit-vsmec"]["formulas"]["Other"][:1])
