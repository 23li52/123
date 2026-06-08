# GM-Gated-MSFlow

**Gaussian Mixture and Gated Multi-Scale Flow for Unsupervised Anomaly Detection**

This repository contains the implementation of GM-Gated-MSFlow, an improved version of MSFlow for unservised anomaly detection on industrial datasets.

## Key Improvements over Original MSFlow

| Component | Original MSFlow | GM-Gated-MSFlow | Benefit |
|-----------|----------------|-----------------|---------|
| **Prior Distribution** | Single Gaussian | Gaussian Mixture Model (GMM) | Captures multi-modal normal patterns |
| **Fusion Mechanism** | Standard coupling | Lightweight attention-gated coupling | Adaptive multi-scale feature selection |
| **Training Objective** | Negative log-likelihood | NLL + PALM loss | Better discrimination between normal and pseudo-anomalies |

## Why These Improvements?

The three components work synergistically to address key challenges in multi-scale anomaly detection:

1. **GMM Prior**: Industrial normal samples often exhibit multiple modes (e.g., different lighting conditions, viewing angles). A single Gaussian prior cannot capture this diversity, leading to false positives. GMM models the multi-modal distribution more accurately.

2. **Attention Gate**: Different anomaly types manifest at different scales. The attention gate adaptively weights the contribution of each scale during fusion, allowing the model to focus on the most informative features for the current input.

3. **PALM Loss**: By generating pseudo-anomalies and enforcing a margin between their likelihood and normal samples, the model learns sharper decision boundaries, improving anomaly discrimination.

## Installation

```bash
# Clone repository
git clone <repository-url>
cd msflow-main

# Install dependencies
pip install -r requirements.txt

# Download datasets
# MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad
# VisA: https://github.com/amazon-science/spot-diff
```

## Quick Start

### 1. Verify Datasets

```bash
python verify_datasets.py
```

### 2. Run Ablation Study (Recommended First Step)

```bash
# Run all ablation experiments on MVTec 5 classes
python run_ablation_quick.py --gpu 0

# Or run on a single class
python run_ablation_quick.py --class bottle --gpu 0
```

### 3. Run Baseline vs Improved

```bash
# Baseline MSFlow
python main.py --mode train --dataset mvtec --class-names bottle --config ablation_A0_baseline

# Improved MSFlow (full model)
python main.py --mode train --dataset mvtec --class-names bottle --config ablation_A5_full
```

### 4. Multi-Seed Experiments (for Paper Results)

```bash
# Run with 3 different seeds
python run_multi_seed.py --dataset mvtec --class bottle --config ablation_A5_full --seeds 9826,1234,5678
```

## Ablation Study

| Experiment | GMM | Gate | PALM | Description |
|------------|-----|------|------|-------------|
| A0 | ✗ | ✗ | ✗ | Baseline MSFlow |
| A1 | ✓ | ✗ | ✗ | + GMM Prior |
| A2 | ✗ | ✓ | ✗ | + Attention Gate |
| A3 | ✗ | ✗ | ✓ | + PALM Loss |
| A4 | ✓ | ✓ | ✗ | + GMM + Gate |
| A5 | ✓ | ✓ | ✓ | Full Model |

## Datasets

### MVTec AD (15 classes)
**Recommended 5 classes for quick experiments:**
- `bottle` (object, easy baseline)
- `capsule` (object, small defects)
- `leather` (texture)
- `tile` (texture, obvious cracks)
- `transistor` (object, complex structure)

### VisA (12 classes)
**Recommended 5 classes for generalization:**
- `candle`, `capsules`, `pcb1`, `pcb2`, `macaroni1`

## Configuration

All configurations are in `configs/` directory:

- `ablation_A0_baseline.py` - Original MSFlow
- `ablation_A1_gmm.py` - + GMM prior only
- `ablation_A2_gate.py` - + Attention gate only
- `ablation_A3_palm.py` - + PALM loss only
- `ablation_A4_gmm_gate.py` - + GMM + Gate
- `ablation_A5_full.py` - Full model

## Results Collection

```bash
python collect_results.py --work-dir ./work_dirs
```

## Citation

If you use this code, please cite:

```bibtex
@article{msflow2023,
  title={MSFlow: Multi-Scale Flow for Unsupervised Anomaly Detection},
  author={...},
  journal={...},
  year={2023}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Original MSFlow implementation
- MVTec AD dataset
- VisA dataset
- FrEIA library for normalizing flows