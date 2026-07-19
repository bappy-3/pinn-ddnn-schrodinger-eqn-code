#!/bin/bash
# Run all experiments for the PINN-DDNN Schrödinger benchmark
# 
# Usage: bash scripts/run_all_experiments.sh
# 
# This script runs the full suite of experiments described in the paper:
# - PINN experiments for ISW, QHO, QAO
# - DDNN experiments for ISW, QHO, QAO
# - Data efficiency study
# - Noise robustness study
# - Extrapolation study

set -e  # Exit on error

echo "============================================================"
echo "  PINN-DDNN Schrödinger Benchmark - Full Experiment Suite"
echo "============================================================"
echo ""

# Create results directories
mkdir -p experiments/results/figures
mkdir -p experiments/results/pinn_isw
mkdir -p experiments/results/ddnn_isw
mkdir -p experiments/results/pinn_qho
mkdir -p experiments/results/ddnn_qho
mkdir -p experiments/results/pinn_qao
mkdir -p experiments/results/ddnn_qao

# Generate datasets if not already present
if [ ! -d "datasets/raw" ] || [ -z "$(ls -A datasets/raw 2>/dev/null)" ]; then
    echo "[1/7] Generating datasets..."
    python scripts/generate_all_datasets.py --output_dir datasets/raw
else
    echo "[1/7] Datasets already present, skipping generation."
fi

# Run PINN experiments
echo ""
echo "[2/7] Running PINN experiments..."
echo "  - PINN: Infinite Square Well"
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_isw.yaml

echo "  - PINN: Quantum Harmonic Oscillator"
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_qho.yaml

echo "  - PINN: Quartic Anharmonic Oscillator"
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_qao.yaml

# Run DDNN experiments
echo ""
echo "[3/7] Running DDNN experiments..."
echo "  - DDNN: Infinite Square Well"
python scripts/run_ddnn_experiments.py --config experiments/configs/ddnn_isw.yaml

echo "  - DDNN: Quantum Harmonic Oscillator"
python scripts/run_ddnn_experiments.py --config experiments/configs/ddnn_qho.yaml

echo "  - DDNN: Quartic Anharmonic Oscillator"
python scripts/run_ddnn_experiments.py --config experiments/configs/ddnn_qao.yaml

# Run data efficiency study (varying training sizes)
echo ""
echo "[4/7] Running data efficiency study..."
python scripts/run_data_efficiency_study.py

# Run noise robustness study
echo ""
echo "[5/7] Running noise robustness study..."
python scripts/run_noise_robustness_study.py

# Run extrapolation study
echo ""
echo "[6/7] Running extrapolation study..."
python scripts/run_extrapolation_study.py

# Generate figures and tables for paper
echo ""
echo "[7/7] Generating paper figures and tables..."
python scripts/generate_paper_figures.py

echo ""
echo "============================================================"
echo "  ALL EXPERIMENTS COMPLETED SUCCESSFULLY"
echo "============================================================"
echo ""
echo "Results saved in: experiments/results/"
echo "Figures saved in: experiments/results/figures/"
echo ""
echo "To view results:"
echo "  - Check experiments/results/*/metrics.json for numerical results"
echo "  - Check experiments/results/figures/ for visualizations"
echo "  - Run jupyter notebooks in notebooks/ for interactive analysis"
