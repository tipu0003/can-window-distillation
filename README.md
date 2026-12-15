# Window composition and multi-view distillation for vehicle intrusion detection

Research software accompanying the CICIoV2024 CAN study by Asha Sohal, Vipin Kumar Verma, Rupesh Kumar Tipu, Vandna Batra and Neha Garg. The official dataset is available at https://www.unb.ca/cic/datasets/iov-dataset-2024.html. The release includes derived scores and row references. Obtain the six decimal source files to repeat training.

## Reproduce tables and figures using the recorded scores

Use Python 3.12 with the versions in requirements.txt. From the repository root run:

    python analyse_scores.py evidence
    python render_results.py evidence figures

The score analysis and figures do not require PyTorch. In evidence/window_scores.npz, each model array contains one row per seed (2026 through 2035) and one column per windows.csv row. The identifier control has one vector. The stream array has 4,000 columns. structural_scores.npz contains the compact students and route controls. diagnostic_scores.npz contains clean and degraded scores, including the reconstruction-error baseline. Degraded-input decisions use thresholds from clean calibration. The detector raises an alert above the 251st smallest of 256 benign calibration scores. Macro-F1 weights both classes equally. Average precision uses the non-interpolated definition.

Zero-based row indices exclude the header. Each mixed window uses the named benign source row and the first k rows of the scenario segment at the listed positions. Each condition combines 320 scenario windows with 512 benign windows. Conditions reuse backgrounds and scenario segments. The 4,000-window stream uses part of the same held-out file region.

## Refit the models

Training uses CPU float32, deterministic algorithms and one PyTorch thread per worker. The study ran up to five workers on an i7-14700 workstation. To run from a fresh checkout:

    python fetch_data.py
    python prepare.py
    python run.py --phase main --workers 5
    python run.py --phase rest --workers 5
    python meta_run.py --workers 4
    python additional.py
    python controls.py
    python pack_scores.py
    python structural_export.py
    python diagnostics.py
    python analyse_scores.py evidence_export
    python render_results.py evidence_export figures

The observations directory holds fitted states, scores and training logs. Completed trial markers support resuming identical runs. Use an empty output directory if inputs or settings change. The auxiliary batch-weighted model in run.py uses constant compatibility. The controller in meta_run.py computes per-window gradient compatibility. The meta_fixed condition uses equal weights. Small and small_fixed use 2,510 parameters. Teacher route ablations disable one route during training and evaluation.

## Contents and provenance

The evidence directory contains row manifests, per-window scores, seed metrics, channel-loss results, per-window controller observations and training traces. training_records.zip contains fit logs and state dictionaries for the analysed variants. source_manifest.json gives SHA-256 hashes of the uncompressed traffic files and Git blob identifiers for the mirror. The six source CSVs remain with the providers.

SHA256SUMS.txt covers the release payload. The software and derived outputs retain CC BY 4.0. The network blocks derive from the implementation archived at https://doi.org/10.5281/zenodo.22005949 by Rupesh Kumar Tipu (catalogued as “Ruesh, Kumar Tipu”). The version-specific archive for these experiments is https://doi.org/10.5281/zenodo.25246690.
