# Trustworthy Machine Learning in Practice: Homework Assignment

**Team:** Sambhav Verma (23AI045) · Himanshu (23AI026)
**Problem 3 scenario:** Variant 3, Track A (Backdoor poisoning), target class 1 (Trouser), 4×4 checkerboard trigger in the top-left corner.

## Contents
| File | Description |
|---|---|
| `TML_Assignment_23AI045_23AI026.ipynb` | Submission notebook: code, plots, tables, written analysis and AI usage log |
| `NOTES.md` | Summary of key results, sensitivity to settings, and design choices |
| `models/` | Saved weights: `model_original`, `model_retrained`, `model_neggradplus` (Problem 2) |

## Problems
1. **Federated learning:** FedAvg on IID vs label-skewed Non-IID Fashion-MNIST, a scaled inverted-update poisoning attack, and coordinate-wise median aggregation as a defense.
2. **Machine unlearning:** forgetting Class 0 with gradient ascent, fine-tuning and NegGrad+, compared against a retrained-from-scratch model, with a loss-distribution privacy audit.
3. **Adversarial attacks:** FGSM/BIM white-box evasion, black-box transfer from an MLP substitute, and BadNets-style backdoor poisoning.

## Running
```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy
jupyter notebook TML_Assignment_23AI045_23AI026.ipynb
```
Fashion-MNIST is downloaded automatically into `data/`. The full run takes about 30 minutes on an Apple M1 (MPS) and less on a Colab GPU.
