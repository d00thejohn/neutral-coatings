# Neutral coatings for inclusions of general shape

Code for the numerical results in

> D. Choi, *Neutral coatings for inclusions of general shape*, 2026.

## Requirements

Python 3 with NumPy and Matplotlib:

    pip install -r requirements.txt

## Reproducing the results

Run the scripts from the top folder. The computed designs are stored in `designs/`, so the first three scripts run without repeating the optimization.

| Script | Result in the paper |
|---|---|
| `verify_examples.py` | Examples 4.5, 4.6, 4.7 |
| `check_remark.py` | Remark 4.4 |
| `make_figures.py` | Figures 1 and 2 |
| `check_linearization.py` | Lemma C.2, compared with finite differences |
| `check_existence.py` | Theorem 4.3, solved numerically for a small core |

## Recomputing the designs

These commands overwrite the files in `designs/`. The last two take about ten minutes each.

    python design_double.py --optimize --core ellipse
    python design_double.py --core ellipse --N 8 --raise-to 16
    python design_double.py --core ellipse --N 16 --raise-to 24
    python design_double.py --optimize --core kite
    python design_double.py --core kite --N 8 --raise-to 16
    python design_ellipse_fig1.py
    python design_triple.py 1.65
    python design_asym.py

## Modules

- `fpt_tools.py`: conformal mappings, Faber polynomials, Grunsky coefficients, boundary integral equations, and the transfer-matrix formula (Theorem 3.4)
- `fpt_system.py`: finite sections of the coupled formulation (Corollary 3.7)

## Use of AI

The code was written with the assistance of Claude (Anthropic).
