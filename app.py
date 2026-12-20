"""MBCM-EcoSolver: Streamlit app.

Run locally:  streamlit run app.py
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mbcm import Params, mbcm_solve, bcm_single, rk4_solve, conserved_H, series_to_text

PALM, OWL, RAT, BAD = "#1F5C3F", "#C07A2C", "#3C4A43", "#C0392B"

st.set_page_config(page_title="MBCM-EcoSolver", page_icon="🦉", layout="wide")

# ---------- presets ----------
BASE = dict(a=1.0, b=0.1, c=1.5, d=0.075, E=0.0, x0=40.0, y0=9.0, T=50.0, h=0.1, n=8)
PRESETS = {
    "Rats & barn owls": {},
    "More owls released": dict(y0=20.0),
    "Owls + light trapping": dict(E=0.3),
    "Long horizon (T = 200)": dict(T=200.0),
}


def apply_preset():
    values = {**BASE, **PRESETS[st.session_state.preset]}
    for k, v in values.items():
        st.session_state[k] = v


if "a" not in st.session_state:
    for k, v in BASE.items():
        st.session_state[k] = v

# ---------- sidebar ----------
with st.sidebar:
    st.header("Scenario")
    st.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset)

    st.subheader("Ecology")
    st.number_input("Rat growth rate, a", min_value=0.0, step=0.05, key="a")
    st.number_input("Predation rate, b", min_value=0.0, step=0.01, key="b", format="%.3f")
    st.number_input("Owl death rate, c", min_value=0.0, step=0.05, key="c")
    st.number_input("Owl gain from prey, d", min_value=0.0, step=0.005, key="d", format="%.3f")

    st.subheader("Management")
    st.number_input("Starting rats, x(0)", min_value=0.1, step=1.0, key="x0")
    st.number_input("Owls released, y(0)", min_value=0.1, step=1.0, key="y0")
    st.number_input("Rat control effort, E", min_value=0.0, step=0.05, key="E",
                    help="Extra removal of rats, e.g. trapping or baiting.")

    st.subheader("MBCM settings")
    st.number_input("Forecast horizon, T", min_value=1.0, max_value=1000.0, step=5.0, key="T")
    st.number_input("Stage length, h", min_value=0.01, max_value=1.0, step=0.01, key="h")
    st.slider("BCM terms per stage", 2, 15, key="n")
    st.caption("Illustrative, scaled parameters. Replace with field data for a real plantation.")

p = Params(**{k: st.session_state[k] for k in BASE})
p.n = int(p.n)

# ---------- solve ----------
@st.cache_data(show_spinner=False)
def solve(params: Params):
    t0 = time.perf_counter()
    t, x, y, first = mbcm_solve(params)
    ms = (time.perf_counter() - t0) * 1000
    xr, yr = rk4_solve(params, params.h / 20, t)
    xb, _ = bcm_single(t, params)
    return t, x, y, first, ms, xr, yr, xb


with st.spinner("Solving with MBCM..."):
    t, x, y, first, ms, xr, yr, xb = solve(p)

err = np.maximum(np.abs(x - xr), np.abs(y - yr))
H = conserved_H(x, y, p)
drift = float(np.max(np.abs(H - H[0])))
rel = np.abs(xb - xr) / np.abs(xr)
fail_idx = np.argmax(rel > 0.01) if np.any(rel > 0.01) else None
peak, mean_rats = float(x.max()), float(x.mean())

# ---------- header ----------
st.title("MBCM-EcoSolver")
st.markdown(
    "Long-term predator–prey forecasts with the **Multistage Banach Contraction Method**: "
    "accurate over many cycles, in analytical series form."
)



tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Simple view", "Population forecast", "Phase portrait (experts)",
     "Accuracy (experts)", "Analytical series (experts)", "About MBCM"]
)

# ---------- simple view for non-specialists ----------
@st.cache_data(show_spinner=False)
def scenario_rats(params: Params):
    _, xs, ys, _ = mbcm_solve(params)
    return float(xs.mean()), float(xs.max()), float(ys.mean())


SCENARIOS = [
    ("Current plan", "As set in the sidebar.", p, "#8A948E"),
    ("Better owl survival", "Nest boxes and protection cut owl deaths by 20%.",
     replace(p, c=p.c * 0.8), PALM),
    ("Rat poison", "Poison removes extra rats, but owls eat poisoned rats and die more often.",
     replace(p, E=p.E + 0.3, c=p.c + 0.3), BAD),
]

with tab0:
    st.subheader("What happens to the rats if we change how we manage the plantation?")
    st.write("MBCM-EcoSolver forecasts rats and barn owls years ahead, so a plantation can test a "
             "plan on screen before trying it in the field.")
    results = [(name, desc, *scenario_rats(sp), color) for name, desc, sp, color in SCENARIOS]
    base_avg = results[0][2]
    cols = st.columns(3)
    for col, (name, desc, avg, pk, owls, color) in zip(cols, results):
        delta = None if name == "Current plan" else f"{(avg - base_avg) / base_avg * 100:+.0f}% rats"
        col.metric(name, f"{avg:.0f} rats on average", delta, delta_color="inverse")
        col.caption(desc)
    fig = go.Figure(go.Bar(
        x=[r[0] for r in results], y=[r[2] for r in results],
        marker_color=[r[5] for r in results],
        text=[f"{r[2]:.0f}" for r in results], textposition="outside",
    ))
    fig.update_layout(title="Average rat population over the forecast",
                      yaxis_title="Average rats", height=380, showlegend=False,
                      yaxis_range=[0, max(r[2] for r in results) * 1.25])
    st.plotly_chart(fig, width="stretch")
    nest, poison = results[1], results[2]
    st.markdown(
        f"- **Helping owls survive lowers rats:** about {base_avg:.0f} → {nest[2]:.0f} rats on average.\n"
        f"- **Poison backfires over time:** it also kills owls, so rats bounce back to about "
        f"{poison[2]:.0f} on average.\n"
        "- **Why MBCM matters:** these effects only show over many breeding cycles, and MBCM "
        "stays accurate that long, while the older BCM fails within the first time unit."
    )
    st.caption("Illustrative, scaled numbers to show how the tool works, not field measurements.")

    with st.expander("Evidence from Malaysian field studies"):
        st.markdown(
            "| Finding | Source |\n"
            "| --- | --- |\n"
            "| Wood rats damage 5–30% of oil palm fruit and 7–10% of palms | Wood & Chung (2003), *Crop Protection* 22(3) |\n"
            "| Barn owls are widely used in Malaysian oil palm, but their effect on rat numbers is still unknown | Puan et al. (2011), *J. Raptor Research* 45(1) |\n"
            "| Barn owls eating poisoned rats suffer secondary poisoning | Noh et al. (2023), *Scientific Reports* 13 |\n"
            "| Nest boxes at one per 25 ha in Sabah: 5.6 eggs and 4.0 fledglings per clutch on average | *J. Raptor Research* (2022), doi:10.3356/JRR-21-08 |\n"
            "| Ten-year mark–recapture record of wood rat numbers in a Johor oil palm estate | Wood (1984), *J. Applied Ecology* 21(2) |\n\n"
            "**Next step:** fit the model to these field records. Real owl numbers are capped by nest boxes, "
            "so a calibrated version will add a nest-box limit and logistic rat growth."
        )

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Max error vs reference", f"{err.max():.1e}")
    c2.metric("Standard BCM fails at", f"t ≈ {t[fail_idx]:.2f}" if fail_idx else "—")
    c3.metric("Peak rat population", f"{peak:.0f}")
    c4.metric("Average rats", f"{mean_rats:.0f}")
    c5.metric("MBCM solve time", f"{ms:.0f} ms")
    compare = st.toggle("Compare with standard BCM", value=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=x, name="Rats (prey)", line=dict(color=RAT, width=2)))
    fig.add_trace(go.Scatter(x=t, y=y, name="Barn owls (predator)", line=dict(color=OWL, width=2.5)))
    ymax = max(x.max(), y.max()) * 1.15
    if compare:
        xb_plot = np.where((xb > -ymax) & (xb < 3 * ymax), xb, np.nan)
        fig.add_trace(go.Scatter(x=t, y=xb_plot, name="Rats, standard BCM",
                                 line=dict(color=BAD, width=2, dash="dash")))
    fig.update_layout(
        title=(f"With control effort E = {p.E}, rats average {mean_rats:.0f} (peak {peak:.0f})"
               if p.E > 0 else
               f"Rats peak at {peak:.0f} and cycle with the owls for all {p.T:g} time units"),
        xaxis_title="Time", yaxis_title="Population", yaxis_range=[0, ymax],
        height=460, legend=dict(orientation="h", y=-0.2), margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")

    df = pd.DataFrame({"t": t, "rats_mbcm": x, "owls_mbcm": y, "rats_reference": xr, "owls_reference": yr})
    st.download_button("Download results (CSV)", df.to_csv(index=False), "mbcm_results.csv", "text/csv")

with tab2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=PALM, width=2), name="MBCM"))
    fig.add_trace(go.Scatter(x=[p.x0], y=[p.y0], mode="markers+text", text=["start"],
                             textposition="middle right", marker=dict(color=OWL, size=10), name="Start"))
    fig.update_layout(xaxis_title="Rats (prey)", yaxis_title="Barn owls (predator)",
                      height=460, showlegend=False, title="Phase portrait")
    st.plotly_chart(fig, width="stretch")

with tab3:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[1:], y=np.maximum(err[1:], 1e-16), line=dict(color=PALM), name="MBCM error"))
    fig.update_layout(yaxis_type="log", xaxis_title="Time", yaxis_title="Absolute error",
                      height=420, title="MBCM error against an RK4 reference (step h/20)")
    st.plotly_chart(fig, width="stretch")
    st.write(f"Drift of the conserved quantity H over the whole horizon: **{drift:.1e}**")

with tab4:
    st.write("MBCM series on the first stage (local time t):")
    st.code(f"x(t) ≈ {series_to_text(first[0])}\ny(t) ≈ {series_to_text(first[1])}")
    st.caption("Each stage has its own series, restarted from the end value of the previous stage.")

with tab5:
    st.markdown("**Model**")
    st.latex(r"\frac{dx}{dt} = a x - b x y - E x, \qquad \frac{dy}{dt} = -c y + d x y")
    st.markdown("**Banach Contraction Method on each stage** — with X = Xₖ + N(X):")
    st.latex(r"u_0 = X_k,\; u_1 = N(u_0),\; u_n = N\Big(\sum_{i=0}^{n-1} u_i\Big) - N\Big(\sum_{i=0}^{n-2} u_i\Big)")
    st.markdown(
        "**Multistage:** split [0, T] into stages of length h. The series on each stage gives an "
        "analytical solution; its end value starts the next stage, so the error stays small over "
        "the whole horizon."
    )
    st.markdown(
        "**References**\n\n"
        "- Daftardar-Gejji, V., & Bhalekar, S. (2009). Solving nonlinear functional equations using "
        "Banach contraction principle. *Far East Journal of Applied Mathematics, 34*(3), 303–314.\n"
        "- Selamat, M. S., Sharil, R., Mohamed, R., & Tokachil, M. N. (2024). A multistage Banach "
        "contraction method for approximate solution of Riccati equation. *AIP Conference Proceedings, "
        "3150*, 030006. [doi:10.1063/5.0228281](https://doi.org/10.1063/5.0228281)\n\n"
        "This app extends MBCM from the Riccati equation to a coupled predator–prey system."
    )

st.caption("MBCM-EcoSolver · INVENTOPIA 2027 prototype")
