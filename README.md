# Adaptive distillation for intrusion detection across network flows and vehicle traffic

Research software and measurements for the study by Asha Sohal, Vipin Kumar Verma, Rupesh Kumar Tipu, Vandna Batra and Neha Garg. Version 3.1.0 covers CICIoV2024, CICIoT2023, UNSW-NB15 and the HCRL Car-Hacking Dataset. Dataset providers retain the source traffic.

## Contents

The Git repository contains executable code, data manifests, numerical summaries, analysis figures, software versions and per-file archive checksums. The complete Distillation_Research_v3_1.zip release asset also contains the following.

- The evidence directory records the source file and source row or contiguous block for every observation. Native HCRL fields include per-frame flags and timestamps and the derived event boundaries.
- The runs directory contains the teacher, fixed and adaptive states, per-window score vectors, epoch losses, training times, controller logs, measured transport plans and routing weights. The controller matrix columns are epoch, batch, training-window ID, five weights and five cosines, in score, transport, graph, moment and ordering order.
- Component, compact-model, forecasting and adaptation experiments retain their own model states and score vectors. Every score vector follows the corresponding windows.csv order. Natural episode handling and rare-event placements are documented in the separate event tables.
- The workstation evidence contains per-call FP32 timings, allocator peaks, operator events, cross-device score checks and telemetry from the measured desktop only. Raw traces distinguish host and device work.
- The summaries directory contains the numerical tables and independent verification of the primary macro-F1, AUROC, average precision and threshold on every teacher and student fit. The supplied scores allow reconstruction of entire precision–recall curves.

## Article displays

The figures directory contains five vector study schematics and nine quantitative plots. The article_tables directory contains the twelve table exports, a cross-index for the integrated and submission layouts, and per-seed stage contrasts and event timing. The cumulative detection curves count missed complete events in the denominator and preserve the 57-event cohort across fitted seeds.

## Reproduce with saved observations

Extract the complete GitHub release asset into an empty directory. Its root contains scripts, runs, sources, summaries and evidence. Install the packages recorded in requirements.txt in a Python 3.12 environment.

    python scripts/verify_and_report.py
    python scripts/plot_study.py summaries figures
    python scripts/export_article_tables.py summaries article_tables

The archive includes both identifier-control vectors. No source traffic download is required to reconstruct the reported tables or figures.

## Acquire and refit

Run these commands from the project root. The training data selection uses benign labels. The numerical model inputs exclude every label, source filename and row ID.

    python scripts/fetch_can.py
    python scripts/acquire.py network
    python scripts/acquire.py hcrl
    python scripts/design.py can
    python scripts/design.py iot
    python scripts/design.py unsw
    python scripts/hcrl_design.py
    python scripts/learn.py can iot unsw hcrl --workers 8 --epochs 20
    python scripts/native_baselines.py can unsw iot hcrl
    python scripts/interventions.py --workers 7
    python scripts/transfer.py
    python scripts/diagnose.py
    python scripts/score_orientation.py
    python scripts/profile_workstation.py
    python scripts/verify_and_report.py
    python scripts/plot_study.py summaries figures
    python scripts/export_article_tables.py summaries article_tables

Use an empty runs directory for fresh fits. Completed trial markers permit resuming identical configurations. One PyTorch CPU thread handles each fit. Independent seeds may run concurrently. Profiling waits for the other study fits and diagnostics to finish. Device timings and sensor support depend on the machine.

## Sources

CICIoV2024 source records have uncompressed SHA-256 and source Git blob digests in sources/ciciov.json. The CICIoT2023 input comes from a fixed revision of the 39-field capture tables. The materialized prefix size and hash for each file appear in sources/network.json. The original UNSW-NB15 partitions are assigned by the provider's documented counts of 175,341 and 82,332. The HCRL source is the archive linked by the dataset authors. Its digest and the digests of the extracted recordings are in evidence/hcrl/design.json.

- CICIoV2024: https://www.unb.ca/cic/datasets/iov-dataset-2024.html
- CICIoT2023: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- HCRL vehicle recordings: https://ocslab.hksecurity.net/Datasets/car-hacking-dataset

The network blocks and certain loss routines derive from the authors' earlier CC BY 4.0 implementation at https://doi.org/10.5281/zenodo.22005949. The version 3.0.0 partitions, fitted predictions, controller optimization, diagnostics and figures belong to the four-dataset study. The software and derived outputs retain CC BY 4.0. Cite the source publications and observe each provider's terms when obtaining traffic data.
