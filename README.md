# GenZyve: Gen Z slang to standard English

A sequence-to-sequence NLP project that rewrites slang sentences into standard
English to make online conversations easier to understand while preserving meaning.
The project compares **T5-small** and **BART-base** using shared data splits.

## Reported results after 10 epochs

| Metric | T5-small | BART-base |
| --- | ---: | ---: |
| Validation SacreBLEU | 88.64 | 89.62 |
| Test SacreBLEU | 88.70 | 88.95 |
| Test chrF | 91.62 | 91.87 |
| Test BERTScore F1 | 0.9769 | 0.9797 |
| Parameters | 60.5 million | 139.4 million |

These scores come from the project owner's supplied results screenshot. They
have not been reproduced from a training run in this repository preparation.
BART has a small numerical lead while T5 uses fewer parameters. Human review is
needed to assess meaning preservation and fluency. See [results](results/README.md)
for provenance, exact figures and interpretation limits.

## Start here

1. Open **[GenZyve_Finetuning.ipynb](GenZyve_Finetuning.ipynb)** in Jupyter or
   Google Colab. Use a GPU runtime or the school's GPU allocation.
2. Use a compatible CUDA-enabled PyTorch installation. Run the setup cell for
   the other dependencies, or install them with `python -m pip install -r requirements.txt`.
3. Place your training CSV at `data/genz_slang_dataset.csv`. It must contain
   `input_text` and `target_text`. Alternatively set `GENZYVE_CSV_PATH`, or set
   `GENZYVE_DATASET_URL` to a Google Drive CSV sharing link.
4. Set `GENZYVE_RUN_ROOT` to a persistent writable directory if the runtime's
   working directory is temporary. Check `RUN_NAME` and `EPOCHS`, then run cells
   in order. The repository defaults to 10 epochs and one GPU.

The notebook downloads pretrained assets from Hugging Face. Initial execution
requires internet access. It trains T5 first, then BART, saves best checkpoints,
selects the model on validation SacreBLEU, evaluates both on the test set, and
provides inference examples. BERTScore is an evaluator, not a third translation model.

## What is included

- `GenZyve_Finetuning.ipynb`: current end-to-end workflow with dataset download support.
- `requirements.txt`: notebook dependency versions, with PyTorch installed separately.
- `reference_preprocessing/`: earlier standalone preprocessing code, notebook,
  annotated 14,772-row CSV, saved preparation reports and tokenization examples.
- `results/`: historical 10-epoch results and their source notes.
- `docs/`: pipeline explanation, earlier editable pipeline slides and source history.
- `data/README.md`: training-data instructions.

**Dataset versions matter:** the archived 14,772-row CSV is an earlier preparation
example. Its identity with the CSV used for the reported training scores has not
been verified. The main notebook requires the experiment's actual CSV and does
not silently substitute the archive. See [source history](docs/provenance.md).

To reproduce only the earlier preprocessing example from the repository root:

```bash
python reference_preprocessing/prepare_data.py   reference_preprocessing/data/GenZyve_Annotated.csv --output prepared_run
```

## Pipeline choices

Cleaning preserves case, punctuation and negation. Emojis become descriptive
text. Stemming, lemmatization and stop-word removal are omitted to retain
information needed for sentence rewriting. The split groups matching inputs
and simple templates to reduce leakage, although other near duplicates may remain.

Each model uses its own pretrained tokenizer. T5 uses SentencePiece Unigram
and the prefix `rewrite slang into standard English: `. BART uses byte-level
BPE without a task prefix. Token IDs and attention masks feed learned embeddings
and contextual representations. Target padding uses `-100` to exclude it from loss.
See the [pipeline explanation](docs/pipeline.md).

## Saved models and reports

The notebook writes to `<GENZYVE_RUN_ROOT>/<RUN_NAME>/`, defaulting to
`GenZyve_runs/genzyve_t5_bart_10epochs_v1/` under the working directory.
Each model's `best_model/` folder contains the model and tokenizer for later
inference. `checkpoints/` contains training checkpoints for matching-run resume.
CSV/JSON reports include split membership, predictions, training history and
evaluation scores. `GenZyve_results_reports.zip` packages lightweight reports,
not model weights.

Re-running a completed training cell reuses its saved result. Changing data or
settings requires a new `RUN_NAME`. Keep outputs on persistent storage. The
trained weight files are not included here and the example inference requires
saved models from a completed run.

## Evaluation and next steps

Use validation data for development and checkpoint selection. Keep the test set
for final reporting. Evaluate meaning preservation, fluency and successful slang
conversion manually, preferably with two independent reviewers. Test BERTScore
uses `distilbert-base-uncased` for both models without baseline rescaling.
Scores are not accuracy percentages and a single run does not establish a robust winner.

## References

- [T5-small](https://huggingface.co/google-t5/t5-small)
- [BART-base](https://huggingface.co/facebook/bart-base)
- [Hugging Face sequence-to-sequence training](https://huggingface.co/docs/transformers/v4.57.1/en/tasks/translation)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)
- [BERTScore](https://github.com/Tiiiger/bert_score)
- [Original slang dataset](https://huggingface.co/datasets/MLBtrio/genz-slang-dataset)
