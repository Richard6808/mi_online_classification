# LOSO transfer results

The complete run is in `results/transfer_learning/loso_full_20261214/`. It uses all nine BCI IV 2a training-session files, one random seed, 300 maximum source-pretraining epochs, 100 target fine-tuning epochs, and 5/10/20/40 labeled calibration trials per class. Each target subject's remaining trials form that fold's test set. The source validation split is drawn only from the eight source subjects. The evaluation unit for paired comparisons is the subject, with nine paired observations.

The table reports mean and subject standard deviation. Values are fractions.

| Shots per class | Method | Accuracy | Macro F1 |
|---:|---|---:|---:|
| 5 | Zero-shot | 0.437 ± 0.129 | 0.397 ± 0.155 |
| 5 | Standard fine-tuning | 0.449 ± 0.111 | 0.432 ± 0.121 |
| 5 | MSFS fine-tuning | 0.465 ± 0.123 | 0.448 ± 0.130 |
| 5 | Target-only | 0.257 ± 0.025 | 0.240 ± 0.027 |
| 10 | Zero-shot | 0.433 ± 0.129 | 0.392 ± 0.156 |
| 10 | Standard fine-tuning | 0.491 ± 0.132 | 0.478 ± 0.141 |
| 10 | MSFS fine-tuning | 0.499 ± 0.139 | 0.486 ± 0.147 |
| 10 | Target-only | 0.264 ± 0.019 | 0.240 ± 0.044 |
| 20 | Zero-shot | 0.430 ± 0.133 | 0.387 ± 0.161 |
| 20 | Standard fine-tuning | 0.525 ± 0.132 | 0.521 ± 0.132 |
| 20 | MSFS fine-tuning | 0.538 ± 0.144 | 0.534 ± 0.145 |
| 20 | Target-only | 0.335 ± 0.072 | 0.324 ± 0.073 |
| 40 | Zero-shot | 0.446 ± 0.130 | 0.400 ± 0.160 |
| 40 | Standard fine-tuning | 0.591 ± 0.136 | 0.588 ± 0.132 |
| 40 | MSFS fine-tuning | 0.590 ± 0.124 | 0.587 ± 0.119 |
| 40 | Target-only | 0.433 ± 0.127 | 0.428 ± 0.126 |

The paired MSFS-minus-standard accuracy gains were +0.016, +0.007, +0.013, and −0.001 for 5, 10, 20, and 40 shots per class. Corresponding unadjusted two-sided Wilcoxon p-values were 0.027, 0.219, 0.086, and 0.957. Macro-F1 gains were +0.016, +0.008, +0.013, and −0.001, with p-values 0.055, 0.203, 0.129, and 0.910. These are exploratory comparisons across several shot settings, with no multiple-comparison correction and only one training seed.

The experiment follows this repository's causal 4–38 Hz filtering and verified 4-second, 1000-sample epochs. The paper's formulation of MSFS is implemented, while its reported preprocessing uses a different input crop and band. The run uses configured MSFS values `loss_min=0.5` and `weight=1.0`. Interpret the numbers as results for this repository's protocol. The same-session split is a trial-level holdout within each `T` session, not a cross-session evaluation.

`subject_results.csv` contains each target subject's metrics, confusion matrix, train time, and inference time. `summary_results.csv` contains means, standard deviations, medians, paired gains, and p-values. `source_pretraining_summary.csv` documents the eight source subjects and selected validation checkpoint for each fold. `figures/` contains the comparison and confusion-matrix plots.

\n