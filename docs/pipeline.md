# GenZyve pipeline

1. **Acquire sentence pairs.** Use slang sentences in `input_text` and standard-English
   rewrites in `target_text`. Slang tags and source labels remain metadata.
2. **Clean while preserving meaning.** Normalize Unicode and whitespace, name emojis,
   and replace URLs and mentions with placeholders. Preserve case, punctuation and
   negation. Do not apply stemming, lemmatization or stop-word removal.
3. **Verify and split.** Remove empty and exact duplicate pairs. Link normalized
   duplicate inputs and matching slang-masked templates. Split approximately 80/10/10
   by groups with seed 42 and reuse the same row membership for both models.
   This heuristic can miss other near duplicates and does not hold out all slang terms.
4. **Tokenize separately.** T5-small uses SentencePiece Unigram, BART-base byte-level
   BPE. Add the rewrite task prefix only for T5. Encode the targets as labels, check
   full sequence lengths, then use dynamic padding and ignore target padding with -100.
5. **Fine-tune.** Adapt both pretrained encoder–decoder models sequentially on a GPU.
   The notebook configures 10 epochs, effective batch size 16 on one GPU, learning
   rates 3e-4 for T5 and 3e-5 for BART, weight decay 0.01 and warmup ratio 0.06.
6. **Select and evaluate.** Choose the best checkpoint and model on validation
   SacreBLEU. Evaluate saved best checkpoints on the held-out test sentences with
   SacreBLEU, chrF and BERTScore. Learned embeddings and contextual representations
   supply features inside the models, rather than a separate TF-IDF stage.
7. **Review and use.** Inspect generated translations for meaning, fluency and slang
   conversion. Load each saved `best_model` folder for inference with the same
   preprocessing and task prefix. Further tuning should use validation data.

The PowerPoint in this folder is an earlier pipeline deck. The main notebook
and this document describe the current training workflow.
