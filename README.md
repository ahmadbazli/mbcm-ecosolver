# MBCM-EcoSolver

Long-term predator–prey forecasting for sustainable, chemical-free rat control, powered by the **Multistage Banach Contraction Method (MBCM)**.

Entry for INVENTOPIA 2027 (FBM-SIIC), Category A2: STEM, Higher Institution Student.

## What it does

- Solves a rat–barn owl Lotka–Volterra model with MBCM, a semi-analytical method that restarts the Banach contraction series on every short stage.
- Shows the population forecast, phase portrait, error against a reference solution, and the analytical series.
- Compares MBCM with the standard single-stage BCM, which loses accuracy within the first time unit.
- Lets users test scenarios: owls released, rat control effort, forecast horizon.

## Method and references

- BCM: Daftardar-Gejji, V., & Bhalekar, S. (2009). Solving nonlinear functional equations using Banach contraction principle. *Far East Journal of Applied Mathematics, 34*(3), 303–314.
- MBCM: Selamat, M. S., Sharil, R., Mohamed, R., & Tokachil, M. N. (2024). A multistage Banach contraction method for approximate solution of Riccati equation. *AIP Conference Proceedings, 3150*, 030006. https://doi.org/10.1063/5.0228281

This project extends MBCM from the Riccati equation to a coupled predator–prey system.

## Model

```
x' =  a x - b x y - E x     (x: rats, prey)
y' = -c y + d x y           (y: barn owls, predator)
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `mbcm.py` | BCM, MBCM and RK4 solvers |
| `paper_results.py` | Reproduces the figures and error table in the extended abstract (needs scipy, matplotlib) |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Colour theme |

## Author

[Your name], [Faculty], Universiti Teknologi MARA. Supervisor: [Supervisor's name].
