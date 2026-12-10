# PG-DOEC

PG-DOEC uses physics-guided deep learning to suppress electromagnetic interference (EMI) in two orthogonal MRI receive coils. It estimates each coil's complex MR signal before root-sum-of-squares (RSS) reconstruction.

![PG-DOEC framework showing cross-coil prediction, calibration, gating and per-coil fusion before RSS reconstruction](assets/framework.png)

## Water phantom at 0 dB input SNR

![phantom. The input, scalar cancellation, FIR, ICER, MEENO and PG-DOEC have NRMSE values of 0.746, 0.182, 0.094, 0.217, 0.575 and 0.072, respectively.](assets/phantom.png)

We applied two known complex gains to one measured phantom signal and added EMI from a separate recording. 

All methods use the same input. [ICER](https://doi.org/10.1109/TBME.2025.3534839) and [MEENO](https://doi.org/10.1109/TBME.2026.3656493) are two-coil adaptations. The outer gate selects the learned reference branch for this slice.

## Reproduce the comparison

Run from the repository root with Python 3.12 on CPU.

```bash
python -m pip install -r requirements.txt
python demo.py
```
