# PSFE LES Cylinder Wake Demo

This demo reconstructs the spanwise-averaged velocity and pressure of an LES cylinder wake at Reynolds number 3900.

- **Physical Configuration Point Expansion (PCPE)** refines the Cartesian lattice along each spatial axis. The added points are sampled for evaluating the governing equations.
- **Multi-Scale Feature Extraction (MSFE)** applies three grouped spatial convolutions with kernel widths 15, 9, and 5, followed by a pointwise readout for $u$, $v$, and $p$.
- **Physics residuals** are computed by automatic differentiation through the reconstruction model. Training uses continuity and two momentum residuals with an effective closure term and a closure-magnitude penalty.

![LES reference fields, PSFE reconstructions, and absolute errors at 0.30 s](results/les_cylinder.png)

## Run the example

Create a Python 3.10 or 3.11 environment. Install a CUDA-enabled PyTorch build for GPU training. Figure generation uses Times New Roman.

```sh
python -m pip install -r requirements.txt
python predict.py --model checkpoints/frame_0002.pt --out generated/prediction.npz
python evaluate.py --prediction generated/prediction.npz --out generated/comparison.npz
python render.py --data generated/comparison.npz --out generated/les_cylinder
```

To train the example using the prepared LES inputs on a CUDA device, run:

```sh
python train.py --teacher example/training_inputs.npz --out generated/training
```

## LES results

The example uses $64\times64$ monitoring locations in each observed snapshot. Results are evaluated at $196\times196$ interior points. The displayed snapshot is the first held-out frame at 0.30 s. The reconstruction columns share a color scale within each variable.

| Relative $L_2$ error | $u$ | $v$ | $p$ |
| --- | ---: | ---: | ---: |
| First held-out frame | 0.71% | 3.02% | 2.19% |
| Pooled over 20 held-out frames | 1.02% | 3.08% | 2.23% |

[First-frame metrics](results/first_frame_metrics.csv) · [Pooled metrics](results/holdout_metrics.csv) · [Per-frame metrics](results/holdout_metrics_by_frame.csv) · [Figure PDF](results/les_cylinder.pdf)
