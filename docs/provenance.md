# Source history and repository preparation

- Main source: `GenZyve_Gdown_Finetuning.ipynb`, recovered December 27, 2026.
  Source SHA-256: `b8a3752c3221289067385ec3b0e96d4defe851f0a7486c7bffa7464f507aca34`.
- Archived preprocessing source: `GenZyve_Preprocessing_Tokenization.zip`.
  Archive SHA-256: `add6c34a6828f038598b967c1f611d72e83108e5b012d03918f0e6baeb815cfa`.
- Earlier pipeline presentation: `GenZyve_pipeline_redesigned.pptx`.
- Historical training results: project owner's December 2, 2026 screenshot.

Repository preparation clears notebook outputs and execution counters, removes
empty cells, removes an embedded personal dataset sharing link, sets the main
notebook to 10 epochs with a distinct run name, and handles `/file/d/.../view`
Drive links by extracting their file ID for gdown. Model training logic and
shared splitting logic otherwise retain the recovered notebook workflow.

The reference preprocessing package uses an earlier dataset and slightly different
normalization/grouping code. Its saved statistics belong only to that package.
Regenerate splits and tokenization from the main notebook for any new experiment.

Generated encoded JSONL datasets, duplicated prepared CSV splits and downloaded
tokenizer caches are reproducible and excluded from this source repository.
Trained model weights and full logs were not supplied to this workspace.

The annotated reference CSV is user-provided. The original work drew on synthetic
data and the Hugging Face `MLBtrio/genz-slang-dataset`. Full row-level provenance
and upstream redistribution terms have not been established here. No new license
grant is asserted for third-party data, model assets or the source code.
