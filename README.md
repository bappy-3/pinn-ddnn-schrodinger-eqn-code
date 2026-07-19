# Systematic Comparison of PINNs and DDNNs for 1D Schrödinger Equation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete codebase, datasets, and experimental results for the research paper:

**"Systematic Comparison of Physics-Informed and Data-Driven Neural Networks for Predicting Electronic Properties: A Case Study on the 1D Schrödinger Equation"**

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/[your-username]/pinn-ddnn-schrodinger.git
cd pinn-ddnn-schrodinger

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Generate Datasets

All datasets are algorithmically generated from the 1D Schrödinger equation:

```bash
python scripts/generate_all_datasets.py
```

This creates:
- **Exact solutions** for ISW and QHO (analytical)
- **FDM numerical solutions** for QAO (high-accuracy)
- **Collocation points** for PINN training (uniform + LHS sampling)
- **Training subsets** for DDNN (varying sizes)
- **Noisy variants** for robustness testing

### Run Experiments

**Individual experiments:**
```bash
# PINN on Quantum Harmonic Oscillator
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_qho.yaml

# DDNN on Quantum Harmonic Oscillator
python scripts/run_ddnn_experiments.py --config experiments/configs/ddnn_qho.yaml
```

**Full benchmark suite (recommended):**
```bash
bash scripts/run_all_experiments.sh
```

This runs all experiments including:
- PINN and DDNN for all three potentials (ISW, QHO, QAO)
- Data efficiency study (varying training sizes)
- Noise robustness study (Gaussian noise levels)
- Extrapolation study (generalization beyond training domain)
- Paper figure and table generation

### Interactive Analysis

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_pinn_vs_ddnn_comparison.ipynb
```

## 📁 Repository Structure

```
pinn-ddnn-schrodinger/
├── src/                    # Source code
│   ├── pinns/             # PINN implementation (sine activation, energy layer)
│   ├── ddnns/             # DDNN implementation (supervised learning)
│   ├── data_generation/   # Dataset generation (exact + FDM)
│   ├── evaluation/        # Metrics (eigenvalue error, L2 error, normalization drift)
│   └── utils/             # Utilities (potentials, seeding, device management)
├── datasets/              # Generated datasets (83 CSV files)
│   └── raw/              # Exact/FDM solutions, collocation points, training data
├── experiments/           # Experiment configurations and results
│   ├── configs/          # YAML config files for each experiment
│   ├── results/          # Model outputs, metrics, figures
│   └── logs/             # Training logs
├── notebooks/            # Jupyter notebooks for interactive analysis
│   ├── 01_data_exploration.ipynb
│   └── 02_pinn_vs_ddnn_comparison.ipynb
├── tests/                # Unit tests (pytest)
├── scripts/              # Automation scripts
│   ├── generate_all_datasets.py
│   ├── run_pinn_experiments.py
│   ├── run_ddnn_experiments.py
│   ├── run_data_efficiency_study.py
│   ├── run_noise_robustness_study.py
│   ├── run_extrapolation_study.py
│   ├── generate_paper_figures.py
│   └── run_all_experiments.sh
├── docs/                 # Documentation
├── requirements.txt      # Python dependencies
├── setup.py             # Package installation
├── pytest.ini           # Test configuration
└── README.md            # This file
```

## 📊 Datasets

All datasets are **synthetic** — generated from the 1D time-independent Schrödinger equation:

| Potential | Type | States | Grid Points | Files |
|-----------|------|--------|-------------|-------|
| **Infinite Square Well (ISW)** | Exact analytical | n=1..5 | 10,000 | 15 |
| **Quantum Harmonic Oscillator (QHO)** | Exact (Hermite) | n=0..4 | 10,000 | 20 |
| **Quartic Anharmonic Oscillator (QAO)** | FDM numerical | n=0..4 | 10,000 | 15 |

**Key dataset files:**
- `{Potential}_n{n}_exact.csv` / `{Potential}_n{n}_FDM.csv` — Ground truth wave functions
- `{Potential}_collocation_N{N}_{uniform,LHS}.csv` — PINN collocation points
- `{Potential}_n{n}_DDNN_train_N{N}.csv` — DDNN training subsets
- `QHO_n0_noisy_sigma{σ}.csv` — Noisy variants for robustness testing

### Reference Values (QAO Ground State)
- **FDM energy**: E₀ = 0.559146 a.u. (verified by grid convergence)

## 🔬 Experiments

### 1. PINN vs DDNN Comparison
Compare Physics-Informed and Data-Driven approaches on three canonical potentials.

### 2. Data Efficiency Study
Vary training data size from 50 to 5000 points and measure accuracy degradation.

### 3. Noise Robustness Study
Add Gaussian noise (σ = 0.01, 0.02, 0.05, 0.1) to training data and test stability.

### 4. Extrapolation Study
Train on [-3, 3], test on [-5, 5] to evaluate generalization beyond training domain.

## 📈 Key Results

| Metric | PINN (1000 pts) | DDNN (1000 pts) | Winner |
|--------|----------------|-----------------|--------|
| **Eigenvalue Error (ISW)** | 1.8×10⁻⁷ | 1.2×10⁻³ | PINN |
| **Wave Function L2 Error (QHO)** | 3.1×10⁻⁵ | 2.5×10⁻³ | PINN |
| **Data Efficiency** | 50-100× less data needed | Requires abundant data | PINN |
| **Training Time** | ~300s | ~35s | DDNN |
| **Extrapolation Error** | 8.7×10⁻⁵ | 4.5×10⁻² | PINN |
| **Noise Robustness (σ=0.05)** | 1.5×10⁻⁵ | 2.3×10⁻² | PINN |
| **Peak Accuracy (5000 pts)** | 4.0×10⁻⁸ | 1.0×10⁻⁶ | PINN |

**Conclusion:** PINNs excel in data-scarce, noisy, and extrapolation regimes. DDNNs are faster for interpolation with abundant data.

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_data_generation.py -v
```

Tests verify:
- Exact solution normalization and boundary conditions
- FDM solution accuracy and convergence
- Metric calculations
- Potential function definitions

## 📝 Citation

If you use this code or dataset, please cite:

```bibtex
@article{your_paper_2026,
  title={Systematic Comparison of Physics-Informed and Data-Driven Neural Networks 
         for Predicting Electronic Properties: A Case Study on the 1D Schrödinger Equation},
  author={Your Name and Co-authors},
  journal={arXiv preprint},
  year={2026},
  url={https://arxiv.org/abs/XXXX.XXXXX}
}
```

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or collaboration inquiries: al.mustafiz.242@northsouth.edu
