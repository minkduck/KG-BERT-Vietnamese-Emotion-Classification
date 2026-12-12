# Run records

`ocab_run_records.zip` holds the records of the runs reported in the manuscript (folders `main`, `tune`, `controls`,
`curves`, `fewshot`, `abox_transfer`, `tbox_expert`, `llm`, `mlcheck`, `lrcheck`, `pretrain`, `smoke`, `abox`) and
`ontology_check.json`. For each run, a JSON file stores the specification (system, dataset, backbone, seed,
hyper-parameters and ontology settings), the training history, the test metrics and the explanation metrics, and an
`.npz` file with the same name stores the per-item test arrays used by the statistics (predicted probabilities and,
for concept models, concept degrees). Runs that failed are not included.

To rebuild the tables without a GPU, copy the archive into the resource dataset as `previous_results.zip` and run the
notebook with `JOB = "aggregate"` (see `../README.md`).
