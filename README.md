# Airfoil Shape Optimizer

![Hero Banner](hero_banner.svg)

Inverse aerodynamic airfoil design using **Class-Shape Transformation (CST)** parameterization, a **Genetic Algorithm (GA)**, and a **300-tree Random Forest Surrogate** with tree-ensemble uncertainty regularization.

## Architecture

![Architecture Diagram](architecture_diagram.svg)

<a href="explainer_demo.mp4"><img src="explainer_preview.gif" width="85%" /></a>

## Key Capabilities

- **13-Variable Inverse Design:** Optimizes 6 upper CST weights (`Au_0..5`), 6 lower CST weights (`Al_0..5`), and Angle of Attack (`AoA` in `[-6, 10]` deg).
- **17-Feature Surrogate Interface:** Builds `[Au_0..5, Al_0..5, Re, AoA, sin_AoA, cos_AoA, Re_AoA]` and predicts `[Cl, Cd, Cm]` with tree-level standard deviation.
- **Physical Geometry Guards:** Enforces thickness bounds (`6%–24%` chord), max-thickness location (`x/c in [0.15, 0.55]`), and trailing-edge closure (`<= 0.008`).
- **QBlade / XFOIL Export:** Outputs 239-point closed-loop Selig `.dat` and `.csv` coordinate files.

## Objective & Observed Regimes

![Objective and Regimes](convergence_plot.svg)

| Profile | Velocity (m/s) | Chord (m) | Reynolds Number | Coordinate Points |
| :--- | :---: | :---: | :---: | :---: |
| `OPT_V40_RE266k` | 4.0 | 1.0 | 266,667 | 239 |
| `OPT_V72_RE480k` | 7.2 | 1.0 | 480,000 | 239 |

## Quick Start

```bash
pip install -r requirements.txt
```

Use [`optimize_interface.py`](optimize_interface.py) to parameterize CST airfoils, evaluate geometry penalties, build the 17-feature DataFrame, and run the Genetic Algorithm with any compatible `[Cl, Cd, Cm]` surrogate callable.
