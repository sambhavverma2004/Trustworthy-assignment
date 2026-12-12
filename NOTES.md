# Experiment notes

Summary of the main numbers and how the results change when key settings change. Collected while running the experiments.

## Key results
| Experiment | Result |
|---|---|
| IID / Non-IID FedAvg | 87.9% / 69.6% |
| Non-IID + attack, FedAvg | 10% (weights NaN at round 9) |
| Non-IID + attack, Median | 30% (best 39%); classes 0–4 at 0% |
| Clean Non-IID, Median | 55.1% (−14.5 points vs FedAvg) |
| Non-IID FedAvg, E = 10 | 71.8% |
| model_original / model_retrained | 90.1% overall; retrained: retain 92.3%, forget 0% |
| NegGrad+ α = 0.1 | retain 90.8%, forget 0.3%, conf 0.0093 |
| FT (1,700 steps) | forget acc still 40.7% |
| FGSM / BIM at ε = 0.1 | 9.2% / 0.8% accuracy |
| Transfer MLP → CNN | 63.1% (ε = 0.1), 90.5% (ε = 0.2) |
| Backdoor ASR (Variant 3) | 98.2% (0.5%), 99.8% (1%), ~100% (5%, 10%); clean acc ≈ 90.3% |

## Sensitivity to settings
| Change | Observed / expected effect |
|---|---|
| Local epochs 2 → 10 | ~same plateau (71.8%); Pullover and Shirt still poor, because the 2-class local task saturates within one epoch |
| Attack scale 5 → 10 | FedAvg diverges sooner (NaN at round 7); Median unchanged (~30%) |
| NegGrad+ α 0.1 → 1.0 | forget acc 0 within ~30 steps, then retain collapses and weights become NaN (~80 steps) |
| ε 0.1 → 0.2 | FGSM ~0%, BIM 0%, transfer 63% → 90.5% |
| Poison rate 0.5% | ASR still 98.2%, clean accuracy unchanged |

## Design choices
- CNN: conv(1→16, 5×5) → pool → conv(16→32, 5×5) → pool → linear(1568→10), 29k parameters, chosen for speed on our hardware.
- FL clients: plain SGD, lr 0.05, batch 64, no momentum; the full weight vector is aggregated.
- Median with K = 10 averages the 5th and 6th values (`torch.median` returns the lower one).
- Unlearning: GA, FT and NegGrad+ all use SGD lr 1e-3 for a fair speed comparison; lr 1e-2 made them diverge.
- `model_retrained` keeps a 10-way head. Unit 0 is never a target, so its class-0 confidence is about 1e-5 rather than 0.1.
- NaN guard: NaN logits make argmax return 0, which shows up as a fake "100% class-0 accuracy" (visible in the attacked FedAvg per-class table).
