# OCAB: Ontology-Constrained Appraisal Bottleneck

Code, ontology files, annotations and run records for the manuscript
*An Ontology-Constrained Appraisal Bottleneck with Differentiable Axioms and Learnable ABoxes for Explainable Emotion
Classification* (Huynh and Pham). The preliminary lexicon-fusion system analysed in Section 4 of the
manuscript is the rest of this repository; `scripts/check_ontology_usage.py` reproduces its audit (Section 4.2).

## Contents

| Path | Content | Manuscript |
|---|---|---|
| `lib/ocab/` | OCAB library: TBox compilation to fuzzy scores, learnable ABox, models and baselines, training, metrics, statistics (`onto.py`, `models.py`, `train.py`, `metrics.py`, `stats.py`, `plan.py`, `jobs.py`, `llm.py`, `worker.py`, `data.py`, `common.py`) | Sections 5–7 |
| `OCAB_Section7_Kaggle.ipynb` | Kaggle notebook that runs every experiment job; generated from `lib/ocab` by `build_notebook.py` | Section 7 |
| `build_resources.py` | Builds the resource dataset (VEO-A ontology, compiled TBox/ABox, data splits, annotation kit) from this repository | Sections 5.2, 6.1 |
| `resources/tbox/` | Expert-revised TBoxes as used in training: TBox-R (`tbox_expert.json`), TBox-R′ (`tbox_expert_keepother.json`, recommended) and the one-change variants | Section 7.5 |
| `resources/tbox/owl/` | OWL 2 DL versions of the original TBox, TBox-R and TBox-R′ (`.ttl` and RDF/XML `.owl`); HermiT: consistent, no unsatisfiable class | Table 6, Section 7.5 |
| `resources/annotation/` | Vietnamese appraisal labels: two human annotators (`annotator_B.csv`, `annotator_D.csv` = H1, H2), adjudicated reference (`vsmec_gold_appraisal_adjudicated.csv`), LLM silver labels, the two TBox reviews (`tbox_review_N1.csv`, `tbox_review_N2.csv`) with agreement and synthesis | Sections 6.1–6.2, 7.5 |
| `resources/abox/` | Linguist-curated ABox revisions, the revised ABox exported with PROV-O provenance (`revised_abox_uitvsmec_mean.nt`) and the ranked revision list | Sections 5.7, 7.6 |
| `resources/ontology/` | VEO-A release used in the experiments: full ontology (`veo_a_full.nt.gz`, N-Triples), TBox with stimuli and SKOS label schemes (`veo_a_tbox.ttl`), SHACL shapes (`shapes.ttl`); identical to the files written by `build_resources.py` | Section 5.2 |
| `resources/ontology_check.json` | HermiT and SHACL result for the VEO-A release used in the experiments | Section 5.2 |
| `ANNOTATION_GUIDELINE.md` | Annotation, adjudication, TBox-review and ABox-curation instructions (Vietnamese verbatim + English) | Sections 6.1–6.2 |
| `tools/` | Web tools used by annotators and experts (`annotation_web/`), TBox-review scripts, LLM annotation codes, `tbox_to_owl.py`, `check_tbox_owl.py` | |
| `results/ocab_run_records.zip` | One JSON record per run (specification, per-item predictions and concept degrees, metrics) for all runs reported in the manuscript | Section 7 |
| `docs/` | Resource description and the written guideline given to the LLM annotator (Vietnamese) | |

Code comments, notebook text and table labels inside the code are partly in Vietnamese and follow the table numbering
of an earlier draft of the manuscript.

## Reproducing

**1. Build the resource dataset** (CPU, about one minute; needs `pandas`, `openpyxl`):

```bash
python ocab/build_resources.py . ocab-resources          # run from the repository root
cp -r ocab/resources/. ocab-resources/                   # add annotations, expert TBoxes, curated ABox
cp ocab/results/ocab_run_records.zip ocab-resources/previous_results.zip   # optional: our run records
```

`build_resources.py` reproduces the resource files used in the experiments byte for byte (VEO-A ontology, `tbox.json`,
compiled ABox, data splits, `sample_key.csv`). `tools/tbox_review/make_tbox_r.py ocab-resources/tbox/tbox.json <dir>`
regenerates the five expert-revised TBoxes from `tbox.json`.

**2. Run on Kaggle.** Upload `ocab-resources` as a private Kaggle dataset, import `ocab/OCAB_Section7_Kaggle.ipynb`,
attach the dataset, select *GPU T4 x2* and *Internet on*, and add a Kaggle Secret `HF_TOKEN` whose account has accepted
the access conditions of `vinai/phobert-base-v2` (and of ViGoEmotions and Llama-3.1 for the jobs that use them). Set
`JOB` in the first code cell:

| `JOB` | Runs | Manuscript |
|---|---|---|
| `aggregate` | rebuilds all tables from the run records (CPU only, with `previous_results.zip`) | Section 7 |
| `smoke` | quick check of every system | |
| `check_ontology` | HermiT consistency and SHACL validation of VEO-A | Section 5.2 |
| `tune`, `main` | hyper-parameter selection and main comparison (10 seeds) | Tables 10–12 |
| `curves`, `controls` | learning curves; layer-wise ontology controls | Sections 7.2, 7.3 |
| `abox_export`, `abox_transfer`, `fewshot` | revised ABox export; ABox and few-shot transfer | Sections 7.6, 7.7 |
| `llm` | Qwen2.5-7B and Llama-3.1-8B zero- and two-shot baselines | Section 7.8, Table 11 |
| `annotation_alpha` | Krippendorff's α and robustness to the reference labels | Fig. 6, Table 16 |
| `tbox_expert` | sensitivity to the expert-revised TBox | Section 7.5, Fig. 9 |

Finished runs are skipped when the notebook's previous output, or `previous_results.zip`, is attached.
Datasets that may not be redistributed (ViGoEmotions, GoEmotions, crowd-enVENT) are downloaded by the notebook.

**3. Check the OWL TBoxes** (needs `rdflib`, `owlready2` and Java):

```bash
python ocab/tools/tbox_to_owl.py ocab-resources/tbox/tbox_expert_keepother.json /tmp/veo_a_tbox_r_prime
python ocab/tools/check_tbox_owl.py ocab/resources/tbox/owl/*.owl
```

**4. Audit of the preliminary system** (Section 4.2; needs `rdflib`, `unidecode`, `numpy`; about ten seconds):

```bash
python scripts/check_ontology_usage.py       # every line should read [OK]
```

## Data and licences

The code and the files created by the authors (ontology, TBoxes, annotations, reviews, run records) are released under
the repository's MIT licence. The annotation files and the web-tool item files repeat the text of the UIT-VSMEC
comments for convenience; UIT-VSMEC is the work of the UIT-NLP group and is subject to its terms (see `data/README.md`).
Annotators are identified only by codes (B, D: annotators; E1: adjudicator; E2: ABox curator; N1, N2: TBox reviewers).

## Citation

See `CITATION.cff`. A citable snapshot of each GitHub release is archived on Zenodo; the DOI of each version is
shown on its Zenodo record and in the Code and data availability statement of the manuscript.
