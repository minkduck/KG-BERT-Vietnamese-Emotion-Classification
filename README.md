# An Ontology-Constrained Appraisal Bottleneck with Differentiable Axioms and Learnable ABoxes for Explainable Emotion Classification

Minh-Duc Huynh, Thi-Thu-Thuy Pham

---

This repository accompanies the manuscript above. It holds the proposed method, OCAB, and the preliminary
lexicon-feature fusion system that the manuscript analyses in its diagnostic study.

| Part | Where | Manuscript |
| :--- | :--- | :--- |
| **OCAB** (proposed method): library, Kaggle notebook, resource builder | [`ocab/`](ocab/README.md) | Sections 5–7 |
| VEO-A ontology and SHACL shapes; original, TBox-R and TBox-R′ TBoxes (JSON and OWL 2); revised ABox with PROV-O provenance and the linguist-curated revisions | `ocab/resources/` | Sections 5.2, 5.7, 7.5, 7.6; Table 6 |
| Vietnamese appraisal annotations of 800 UIT-VSMEC comments, annotation guideline, two expert reviews of the TBox | `ocab/resources/annotation/`, [`ocab/ANNOTATION_GUIDELINE.md`](ocab/ANNOTATION_GUIDELINE.md) | Sections 6.1, 6.2; Fig. 6; Tables 9, 16 |
| Records of all OCAB runs reported in the manuscript | [`ocab/results/`](ocab/results/README.md) | Section 7 |
| Ontology-usage audit of the preliminary system | `scripts/check_ontology_usage.py` | Section 4.2; Table 4; Fig. 2 |
| English semantic controls of the preliminary system (RawGate-Zero, RawGate-Shuffled) | `notebooks/06-english-crosslingual/`, `results/english/` | Section 4.3; Figs. 3–4 |
| Preliminary system: PhoBERT/ViSoBERT–ontology fusion (RawGate), VEO v1 ontology | `src/`, `notebooks/01`–`05`, `ontology/`, `configs/` | Section 4 |

### Quick start

```bash
git clone https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification.git
cd KG-BERT-Vietnamese-Emotion-Classification

# OCAB: build the resource dataset, then run ocab/OCAB_Section7_Kaggle.ipynb on Kaggle (see ocab/README.md)
python ocab/build_resources.py . ocab-resources

# Audit of the preliminary system (Section 4.2): every line should read [OK]
pip install rdflib unidecode numpy
python scripts/check_ontology_usage.py
```

Full instructions for OCAB, including the experiment jobs and the tables they produce, are in
[`ocab/README.md`](ocab/README.md).

---

# Preliminary system: PhoBERT–ontology fusion (RawGate)

The rest of this README documents the preliminary system analysed in Section 4 of the manuscript. It was first
released with an earlier manuscript, and **the table, figure and section numbers below refer to that earlier
manuscript, not to the OCAB manuscript**. Section 4 of the OCAB manuscript shows that this pipeline read only part of
its ontology, that its ontology vector did not beat semantic controls in English, and that its Vietnamese gain over
PhoBERT was confounded by input segmentation.

## Overview & Experiment Groups

The preliminary system is **RawGate**: a sigmoid gate $g = \sigma(W h + b)$ computed from the sentence representation $h \in \mathbb{R}^{768}$, applied element-wise to a 24-dimensional ontology vector $o \in \mathbb{R}^{24}$, with the concatenated vector $[h; g \odot o]$ passed to the classification head. It comes with a **two-tier explainability framework**:
- **Tier-1 (Intrinsic Ontology Trace):** Sub-symbolic trace mapping from input text tokens to ontological elements (lexical entry $\to$ evocation $\to$ stimulus $\to$ emotion), accessible via `OntologyEngine.getvector(text, debug=True)`.
- **Tier-2 (Post-hoc Explanations):** Post-hoc feature attribution and local explanations via SHAP and LIME (`notebooks/05-shap-lime/`).

The experimental pipeline is organized into **5 evaluation groups**:

1. **`01-phobert-fusion-ablation/`** — Fusion ablation on **PhoBERT-base-v2**. The variants reported in the paper are the PhoBERT-base-v2 baseline, RawConcat, **RawGate (proposed)**, DenseConcat, and DenseGate (paper Table 4). The notebooks also contain exploratory variants (deep projection, wide projection) that are **not** reported in the paper.
2. **`02-visobert-fusion-ablation/`** — The same four fusion variants on **ViSoBERT**, plus a bottleneck residual gate (paper Table 5). An ontology concept cross-attention variant in these notebooks is exploratory and **not** reported in the paper.
3. **`03-lexicon-vs-ontology/`** — Comparison of knowledge sources: no external knowledge (Baseline), a **VnEmoLex** (Doãn & Lưu, 2022) feature vector concatenated with the sentence representation, and our ontology with RawGate on both PhoBERT and ViSoBERT backbones (paper Table 6).
4. **`04-final-model-comparison/`** — **Re-implemented hybrid fusion baselines**. Re-implementations of the core fusion mechanisms of **ALDONAr**, **KEAHT**, and **CombViSA** on a common ViSoBERT encoder fed our 24-dimensional ontology vector. These are re-implemented baselines for comparison, not reproductions of the original systems, and not our contribution (paper Table 7).
5. **`05-shap-lime/`** — Post-hoc SHAP and LIME analysis notebooks producing local feature attributions and multi-class ROC evaluations (paper Figure 5 and Section 5.7.2).

---

## Earlier Manuscript ↔ Code Mapping Table

| Earlier Manuscript Section / Table / Fig | Experiment / Concept | Notebook Path | Model Class / Flags | Associated Config |
| :--- | :--- | :--- | :--- | :--- |
| **Table 4** | PhoBERT Fusion Ablation | `notebooks/01-phobert-fusion-ablation/*.ipynb` | `PhoBERT_Fusion_V2` (`fusion_type`: `none`, `concat`, `gate`) | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |
| **Table 5** | ViSoBERT Fusion Ablation | `notebooks/02-visobert-fusion-ablation/*.ipynb` | `ViSoBERT_Fusion` (`none`, `concat`, `gate`), `ViSoBERT_DeepOntology_V2` / `ViSoBERT_Residual_Fusion` (`residual_gate`) | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |
| **Table 6** | Lexicon vs. Ontology | `notebooks/03-lexicon-vs-ontology/*.ipynb` | `Model_Baseline`, `Model_VnEmoLex_Concat`, `Model_Ontology_RawGate` | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |
| **Table 7** | Re-implemented Fusion Baselines | `notebooks/04-final-model-comparison/*.ipynb` | `ViSoBERT_Baseline`, `ALDONAr_Model`, `KEAHT_Model`, `CombViSA_Model` | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |
| **Tables 8–10** | Symbolic Rule Post-Processing | Notebook rule evaluation cells | Inline `NeuroSymbolicReasoner` classes | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |
| **Figure 4 & Sec 5.7.1** | Intrinsic Ontology Trace | Diagnostic cells & tests | `OntologyEngine.getvector(text, debug=True)` | `configs/*.yaml` |
| **Figure 5 & Sec 5.7.2** | Post-Hoc SHAP & LIME Analysis | `notebooks/05-shap-lime/*.ipynb` | `PhoBERT_Fusion_V2` (`fusion_type="gate"`) | `configs/{vsfc, vsfc_ekman, vsmec}.yaml` |

---

## Repository Structure

```
.
├── README.md                     # This file
├── README_ENGLISH_EXTENSION.md   # English semantic-control experiment (preliminary system)
├── AUDIT_REPORT.md               # Technical audit report matching code to the earlier manuscript
├── LICENSE                       # MIT License
├── CITATION.cff                  # Citation metadata (CFF format)
├── .zenodo.json                  # Metadata for the Zenodo archive of each GitHub release
├── requirements.txt              # Python dependencies (preliminary system)
├── requirements_english.txt      # Python dependencies (English experiment)
├── .gitignore                    # Version control ignore list
│
├── ocab/                         # OCAB (proposed method); see ocab/README.md
│   ├── README.md                 # Contents, reproduction steps, Kaggle jobs ↔ manuscript tables
│   ├── ANNOTATION_GUIDELINE.md   # Appraisal annotation, adjudication, TBox-review and ABox-curation instructions
│   ├── OCAB_Section7_Kaggle.ipynb  # Kaggle notebook that runs every experiment job
│   ├── build_notebook.py         # Generates the notebook from lib/ocab
│   ├── build_resources.py        # Builds the resource dataset (VEO-A, compiled TBox/ABox, splits, annotation kit)
│   ├── lib/ocab/                 # OCAB library (TBox compilation, learnable ABox, models, training, metrics, statistics)
│   ├── resources/                # VEO-A ontology, TBoxes (JSON, OWL 2), revised ABox, annotations, TBox reviews
│   ├── results/                  # ocab_run_records.zip: one record per reported run
│   ├── tools/                    # Annotation web tools, LLM annotation codes, TBox-review and OWL scripts
│   └── docs/                     # Resource description and LLM annotation guideline (Vietnamese)
│
├── ontology/
│   ├── README.md                          # Knowledge Graph release notes & version mapping
│   ├── ekman_appraisal_ontology.rdf       # Revision release for UIT-VSFC (91,005 triples)
│   ├── ekman_appraisal_ontology_v1.rdf    # VEO v1: release for VSFC-Ekman & UIT-VSMEC (90,420 triples)
│   ├── ekman_appraisal_ontology_v2.rdf    # Release used for the English experiment
│   └── english_nrc_ontology_v2_build_summary.json  # Build summary of the English lexicon
│
├── data/
│   ├── README.md                 # Dataset documentation, provenance & licensing notices
│   ├── vsfc/vsfc.zip             # UIT-VSFC Sentiment Dataset (UIT-NLP)
│   ├── vsmec/uit-vsmec.zip       # UIT-VSMEC Emotion Dataset (UIT-NLP)
│   └── vsfc-ekman/
│       ├── vsfcekman.zip         # Derived VSFC-Ekman Emotion Dataset (Authors)
│       └── LABELING.md           # Annotation provenance & derivation protocol
│
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Reproducibility utilities (seed_everything, config loading)
│   ├── language_adapters.py      # Tokenizer adapters (Vietnamese, English)
│   ├── ontology_engine.py        # Ekman ontology query engine & vectorizer (VSFC & Ekman/VSMEC)
│   ├── significance_test.py      # Non-parametric paired permutation test module
│   ├── data_loading.py           # Unified data loaders (direct .zip / directory support)
│   └── models/
│       ├── __init__.py
│       ├── phobert_fusion_models.py    # PhoBERT fusion & deep projection architectures
│       ├── visobert_fusion_models.py   # ViSoBERT fusion & cross-attention architectures
│       ├── lexicon_ontology_models.py  # VnEmoLex vs. Ontology comparative models
│       ├── final_comparison_models.py  # ViSoBERT Baseline, ALDONAr, KEAHT, and CombViSA
│       └── transformer_fusion_models.py  # Backbone-agnostic fusion models (English experiment)
│
├── configs/
│   ├── vsfc.yaml                 # Configuration & parameters for UIT-VSFC (3-class)
│   ├── vsfc_ekman.yaml           # Configuration & parameters for VSFC-Ekman (7-class)
│   └── vsmec.yaml                # Configuration & parameters for UIT-VSMEC (7-class)
│
├── notebooks/
│   ├── 01-phobert-fusion-ablation/     # Group 1: PhoBERT-base-v2 ablation experiments
│   ├── 02-visobert-fusion-ablation/    # Group 2: ViSoBERT ablation experiments
│   ├── 03-lexicon-vs-ontology/         # Group 3: VnEmoLex vs. Ontology experiments
│   ├── 04-final-model-comparison/      # Group 4: Re-implemented hybrid fusion baselines
│   ├── 05-shap-lime/                   # Group 5: Post-hoc SHAP & LIME explainability
│   └── 06-english-crosslingual/        # English semantic controls (DailyDialog, MELD)
│
├── scripts/
│   ├── check_ontology_usage.py   # Re-runs the ontology-usage audit of the OCAB manuscript (Section 4.2)
│   ├── run_experiment.py         # Runner for the English experiment
│   └── build_english_lexicon.py  # Builds the English NRC-based lexicon
│
└── results/
    ├── README.md                 # Documentation for experiment logs & reproduction status
    ├── aggregate.py              # Automated per-seed aggregation script (sample std ddof=1)
    ├── VERIFICATION.md           # Cell-by-cell verification matrix for the earlier manuscript's tables
    └── english/                  # Five-seed English results
```

> **Data Attribution Notice:** UIT-VSFC and UIT-VSMEC belong to their original authors (UIT-NLP); please cite and follow their original terms of use.

---

## Installation & Setup

### 1. Hardware & Environment
- Experiments were run on Kaggle notebooks with 2x NVIDIA T4 GPUs.
- **Python:** $\ge 3.10$
- **PyTorch:** $\ge 2.0$

### 2. Environment Setup

```bash
# Clone the repository
git clone https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification.git

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
# .venv\Scripts\activate   # On Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Ontology Hyper-Parameters, Random Seeds & Significance Testing

### Hyper-Parameters & Single Committed Run Seeds
The exact ontology vectorizer hyper-parameters and example single-run seeds are preserved in `configs/*.yaml`:

| Configuration | Default Conf * | Manual Boost * | Negation Attenuation | Alpha Similarity | PhoBERT Seed (Committed) | ViSoBERT Seed (Committed) | Lexicon/Onto Seed (Committed) | Baselines Seed (Committed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vsfc.yaml`** | 0.90 | *Not applied* | 0.40 | 0.20 | 123 | 2025 | 42 | 1234 |
| **`vsfc_ekman.yaml`** | 0.85 | *Not applied* | 0.50 | 0.20 | 0 | 2025 | 1234 | 42 |
| **`vsmec.yaml`** | 0.85 | *Not applied* | 0.50 | 0.20 | 1234 | 42 | 42 | 2025 |

> **Notes on Hyper-Parameters and Seeds:**  
> - **Default Conf \***: The fallback confidence used for evocations that carry no `confidenceScore` in the ontology.  
> - **Manual Boost \***: Present in the configuration (`1.2` / `null`) but never applied by the ontology engine, so it has no effect on the outputs.  
> - **Per-Model Seed Columns**: The seed columns in the table above record the seed of the **single committed example run** for that group, not the full set.  
> - **Multi-Seed Results**: Every result reported in the paper is the **mean and sample standard deviation ($\text{ddof}=1$) over the five seeds `0, 123, 1234, 2025, and 42`**, each run as a separate execution and aggregated afterwards.

### Statistical Significance Testing
- `src/significance_test.py` implements a non-parametric paired sample/prediction-level permutation test ($10,000$ resamples, two-sided test statistic $| \text{metric}_B - \text{metric}_A |$, reporting both Macro-F1 and Accuracy $p$-values).
- **Note:** These tests are exploratory. The paper reports mean and standard deviation over five seeds and does not base any claim on p-values (see Section 4.4 of the paper).

---

## Ontology Knowledge Graph Releases

The repository provides both releases of the Ekman & Cognitive Appraisal Knowledge Graph under `ontology/`:

| File Path | Total Triples | Target Experiments / Datasets | Details |
| :--- | :---: | :--- | :--- |
| **`ontology/ekman_appraisal_ontology.rdf`** | **91,005** | **UIT-VSFC** (3-class Sentiment) | Revision release with refined polarity weights. |
| **`ontology/ekman_appraisal_ontology_v1.rdf`** | **90,420** | **VSFC-Ekman** & **UIT-VSMEC** (7-class Emotion) | VEO v1, the release audited in Section 4.2 of the OCAB manuscript (Table 2 of the earlier manuscript). |
| **`ontology/ekman_appraisal_ontology_v2.rdf`** | – | DailyDialog & MELD (English) | Release with appraisal inference used for the English semantic controls. |

See [`ontology/README.md`](ontology/README.md) for full individual and property breakdowns. VEO-A, the revised
ontology used by OCAB, is in `ocab/resources/ontology/` (see [`ocab/README.md`](ocab/README.md)).

---

## English Cross-Lingual Confirmatory Extension

The repository includes the completed English external-validation experiment of the preliminary system, reported
as the semantic controls in Section 4.3 of the OCAB manuscript:

- **Datasets:** DailyDialog and MELD
- **Backbone:** RoBERTa-base
- **Models:** `baseline`, `nrcflat`, `rawgate_zero`, `rawgate_shuffled`, `rawgate`
- **Seeds:** `0, 42, 123, 1234, 2025`
- **Completed runs:** **50/50**
- **Ontology:** `ontology/ekman_appraisal_ontology_v2.rdf`
- **Runner:** `scripts/run_experiment.py`
- **Kaggle runner:** `notebooks/06-english-crosslingual/English_5seed_confirmatory_resume_v10_2.ipynb`
- **Public-safe results:** `results/english/confirmatory_5seed/`

The English experiment adds ontology-v2 appraisal inference and two semantic controls: **RawGate-Zero** and **RawGate-Shuffled**. The five-seed results show that the predictive advantage observed for RawGate in the Vietnamese PhoBERT ablation does **not** automatically transfer to English dialogue emotion classification: NRC-flat is strongest on DailyDialog Macro-F1, while the RoBERTa text-only baseline is strongest on MELD.

See [`README_ENGLISH_EXTENSION.md`](README_ENGLISH_EXTENSION.md) for reproduction instructions and [`results/english/confirmatory_5seed/README.md`](results/english/confirmatory_5seed/README.md) for the canonical corrected five-seed summaries.

---

## Availability and citation

Code, ontology resources, annotations and run records: https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification

Each GitHub release is archived on Zenodo with its own DOI; version 2.0.0 is the release cited in the OCAB manuscript.
Citation metadata is in [`CITATION.cff`](CITATION.cff). The code and the files created by the authors are released
under the MIT licence; UIT-VSFC and UIT-VSMEC belong to the UIT-NLP group and are subject to their terms.
