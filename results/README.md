# Reported 10-epoch comparison

`reported_10_epoch_results.csv` transcribes the results screenshot supplied by
the project owner in the December 2, 2026 conversation. The owner confirmed
10 training epochs. These are historical reported results, not a run performed
while preparing this repository. The exact training CSV, split manifest,
checkpoint files, training logs and per-sentence predictions for that run
were not available in the recovered project files.

BART-base leads by 0.2573 test SacreBLEU points with approximately 2.30 times
as many parameters. These single-run differences do not establish statistical
significance. SacreBLEU and chrF are not accuracy percentages. BERTScore uses
the same DistilBERT evaluator for both models without baseline rescaling.

Test losses use different token vocabularies and should not rank model quality
directly. Evaluation wall time includes loss computation, generation and
metrics, so it is not a pure inference-latency measurement.
