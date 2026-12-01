#!/bin/bash
set -e
cd "$(dirname "$0")"
# Small LDA fits on many OpenBLAS threads are ~40x slower than single-threaded.
export OPENBLAS_NUM_THREADS=1

python calculate_online_cursor_metrics.py
python plot_controls_performance_json.py
python plot_online_cursor_metrics.py

python plot_single_electrode_decoding.py
python plot_simnets.py
python classify_sweep_25_class.py
python plot_dpca.py
