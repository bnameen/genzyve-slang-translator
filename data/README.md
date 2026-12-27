# Training data

Place the CSV used for your experiment at `data/genz_slang_dataset.csv`, or set
`GENZYVE_CSV_PATH` to its path. Required columns: `input_text`, `target_text`.
Optional slang metadata: `slang`, `slang_terms` or `slang_term`.

The earlier annotated CSV in `reference_preprocessing/data/` has 14,772 rows.
It is an archived preprocessing example, not verified as the exact CSV behind
the reported 10-epoch scores. Do not silently substitute it when reproducing those scores.

The training CSV is ignored by Git by default. No Google Drive sharing link is
embedded in the repository notebook. You can set `GENZYVE_DATASET_URL` to a
Drive CSV link to use the notebook's download path instead of a local file.
