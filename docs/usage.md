# Usage Guide

## Quick Start

### 1. Installation

```bash
git clone https://github.com/[your-username]/pinn-ddnn-schrodinger.git
cd pinn-ddnn-schrodinger
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Generate Datasets

```bash
python scripts/generate_all_datasets.py
```

### 3. Run Individual Experiments

**PINN (Quantum Harmonic Oscillator):**
```bash
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_qho.yaml
```

**DDNN (Quantum Harmonic Oscillator):**
```bash
python scripts/run_ddnn_experiments.py --config experiments/configs/ddnn_qho.yaml
```

### 4. Run Full Benchmark Suite

```bash
bash scripts/run_all_experiments.sh
```

This runs all experiments including:
- PINN and DDNN for all three potentials
- Data efficiency study
- Noise robustness study
- Extrapolation study
- Paper figure generation

### 5. Interactive Analysis

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_pinn_vs_ddnn_comparison.ipynb
```

## Project Structure

```
pinn-ddnn-schrodinger/
├── src/                    # Source code
│   ├── pinns/             # PINN implementation
│   ├── ddnns/             # DDNN implementation
│   ├── data_generation/   # Dataset generation
│   ├── evaluation/        # Metrics and visualization
│   └── utils/             # Utility functions
├── datasets/              # Generated datasets
│   └── raw/              # Exact/FDM solutions, collocation points, training data
├── experiments/           # Experiment configurations and results
│   ├── configs/          # YAML configuration files
│   └── results/          # Model outputs, metrics, figures
├── notebooks/            # Jupyter notebooks for analysis
├── tests/                # Unit tests
├── scripts/              # Bash/Python automation scripts
└── docs/                 # Documentation
```

## Configuration Files

Each experiment is controlled by a YAML configuration file in `experiments/configs/`.

Example: `pinn_qho.yaml`
```yaml
experiment_name: pinn_qho_ground_state
potential: qho
omega: 1.0
quantum_number: 0

domain: [-10.0, 10.0]
N_grid: 10000

model:
  hidden_layers: [64, 64, 64, 64]
  activation: sine

training:
  epochs: 50000
  lr: 0.001
  lr_decay_step: 5000
  lr_decay_factor: 0.5

loss_weights:
  lambda_pde: 1.0
  lambda_bc: 100.0
  lambda_norm: 10.0

collocation:
  N: 1000
  sampling: uniform
```

## Extending the Code

### Adding a New Potential

1. Define the potential function in `src/utils/__init__.py`:
```python
def potential_custom(x, params):
    return params['a'] * x**2 + params['b'] * x**4
```

2. Create a config file in `experiments/configs/`

3. Run the experiment:
```bash
python scripts/run_pinn_experiments.py --config experiments/configs/pinn_custom.yaml
```

### Modifying Network Architecture

Edit the `model` section in the YAML config:
```yaml
model:
  hidden_layers: [128, 128, 128]  # Deeper network
  activation: tanh               # Different activation
```

## Citation

If you use this code, please cite:

```bibtex
@article{your_paper_2026,
  title={Systematic Comparison of Physics-Informed and Data-Driven Neural Networks 
         for Predicting Electronic Properties: A Case Study on the 1D Schrödinger Equation},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2026}
}
```
