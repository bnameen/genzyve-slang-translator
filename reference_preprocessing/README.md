# GenZyve: preprocessing and tokenization

Implements stages 03 and 04 in GenZyve_pipeline_redesigned.pptx. Models: T5-small and BART-base. The shared rows are split once, then encoded separately. No model training was performed.

## Start here

1. Extract this ZIP.
2. Open `GenZyve_Preprocessing_Tokenization.ipynb` in Google Colab or Jupyter.
3. Run cells from top to bottom. On Colab, upload your CSV when prompted.

The notebook is self-contained; it includes its helper functions. A CPU is sufficient. First-time tokenization downloads tokenizer files from Hugging Face, not model weights. Saved tokenizer folders in this package can be used for offline loading.

Or run locally:

```bash
python -m pip install -r requirements.txt
python prepare_data.py data/GenZyve_Annotated.csv --output prepared_run
```

## Completed results

- Input: 14,772 rows; `slang`, `input_text`, `target_text`.
- No empty fields or exact duplicate sentence pairs. All rows retained.
- Training: 11,627 (78.71%); validation: 1,619 (10.96%); test: 1,526 (10.33%).
- Split seed: 42. 7,212 connected groups; largest group: 102 rows.
- Zero shared normalized inputs or identified template groups across subsets.
- Grouping is heuristic; it does not detect every possible near duplicate. Fractions apply to groups, so row ratios are approximate.
- Ten normalized input groups have multiple target versions, listed in `multiple_targets.csv`. These are retained together; different targets can be valid paraphrases and were not automatically judged incorrect.
- The initial tokenization exposed unknown emoji tokens in 21 T5 input rows. The common preprocessing now replaces emojis with literal English names for both models. The original 21 strings are retained in `normalization_changes.json`.
- No semantic editing, lowercasing, stemming, lemmatization, or stopword removal of stored model text.
- Final unknown-token rows: 0 for both models, in both inputs and targets.
- Length ceilings: 128 input and 128 target tokens. No truncation was needed. T5 maximum: 37 input / 43 target tokens; BART: 22 input / 40 target tokens.
- T5 prefix: `rewrite slang into standard English: `. BART uses no prefix.
- Encoded data is unpadded. Per-batch dynamic padding is demonstrated; label padding is -100.

## Files

- `data/GenZyve_Annotated.csv`: exact supplied file, copied without modification.
- `prepared/preprocessed.csv`: processed text with traceable row IDs.
- `prepared/train.csv`, `validation.csv`, `test.csv`: readable shared splits.
- `prepared/split_membership.csv`: row-to-group and split mapping.
- `prepared/*_report.json`: preparation/tokenization statistics and checks.
- `prepared/normalization_changes.json`: before/after strings.
- `prepared/multiple_targets.csv`: normalized inputs with multiple target versions.
- `prepared/t5_small/` and `prepared/bart_base/`: JSONL encodings, saved tokenizer, examples.

Token IDs are model-specific. Do not swap tokenizer files or encoded datasets between models. Row IDs and slang are metadata, not model features. No embeddings or decoder predictions were computed. Use the same emoji naming and prefix at inference. Structural checks do not independently verify annotation meaning.

References: https://huggingface.co/docs/transformers/tasks/translation and https://huggingface.co/docs/transformers/main_classes/data_collator .
