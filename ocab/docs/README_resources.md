# ocab-resources

Tài nguyên cho notebook `OCAB_Section7_Kaggle.ipynb` (Mục 7 của bài báo). Tải toàn bộ thư mục này lên Kaggle thành một dataset **Private** tên `ocab-resources`.

| Thư mục | Nội dung |
|---|---|
| `ontology/veo_a_full.nt` | VEO-A 2.0.0: TBox (Bảng 6), cá thể appraisal/valence, stimulus, 16 dạng phủ định, 10.879 mục từ, 6.508 evocation, lược đồ SKOS cho nhãn UIT-VSMEC/GoEmotions/ViGoEmotions (N-Triples). |
| `ontology/veo_a_tbox.nt`, `veo_a_tbox.ttl` | Chỉ TBox + stimulus + SKOS (dùng cho HermiT). |
| `ontology/shapes.ttl` | SHACL shapes (Evocation, LexiconEntry, NegationCue, Stimulus). |
| `ontology/ekman_appraisal_ontology*.rdf` | Bản ontology gốc v1 (90.420 triple) và bản UIT-VSFC, dùng cho baseline RawGate. |
| `tbox/tbox.json` | 14 khái niệm, định nghĩa cảm xúc dạng công thức, tiên đề bao hàm/loại trừ, công thức nhãn cho từng dataset, ánh xạ GoEmotions→Ekman, ánh xạ crowd-enVENT (Bảng 7). |
| `abox/abox_compiled.json` | ABox đã biên dịch: mục từ, evocation (κ, loại bằng chứng, vector a_j trên 14 khái niệm), dấu phủ định. `abox/stats.json`: thống kê và các thay đổi so với v1. |
| `data/uit-vsmec`, `data/uit-vsfc` | CSV `text,label` theo split gốc (5.548/686/693 và 11.426/1.583/3.166). |
| `legacy/src` | `OntologyEngine` 24 chiều của hệ thống sơ bộ (baseline RawGate). |
| `concepts/cbllm_concepts_vi.json` | 40 khái niệm phẳng cho baseline CB-LLM-style. |
| `annotation/` | Bộ gán nhãn appraisal tiếng Việt (800 bình luận, 600 train + 200 test) và hướng dẫn; nhãn **silver** do LLM (Claude) gán cho cả 800 câu (`annotator_C_claude.csv`, `vsmec_appraisal_silver.csv`) kèm báo cáo kiểm tra (`silver_report.json`); bản trống 200 câu test cho người gán nhãn. |
| `tools/` | Mã tạo lại bộ tài nguyên (`build_resources.py`) và nhãn silver (`build_silver.py` + `llm_annotation/`). |

ViGoEmotions, GoEmotions và crowd-enVENT không được đóng gói lại; notebook tải chúng trực tiếp (xem `../README.md`, mục *Reproducing*).

Các thay đổi so với ontology v1: sửa range của `evokesAppraisal` (trỏ tới cá thể appraisal), Surprise không mang valence, mọi stimulus nền dương/âm được dùng cho nhãn valence yếu, 13 evocation thiếu loại bằng chứng được gán `Legacy_Curated`, 1 evocation không phân giải được bị loại, cạnh tương đồng và stimulus trỏ tới cá thể nhãn cảm xúc `emo_*` (không còn dùng lớp làm cá thể), cả 16 dạng phủ định đều được bộ so khớp sử dụng, namespace mới `https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification/veo-a#`.
