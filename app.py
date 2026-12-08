"""Run the fitted-model dashboard with streamlit run app.py."""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from dynamicmatching.bellman import choices, create_netflow, incumbent_population, overallPQ
from dynamicmatching.entry import entry_mass
from dynamicmatching.graphs import matched_process_plot
from dynamicmatching.helpers import CF, callbacks
from dynamicmatching.loading import checkpoint_dir, load_data, load_model
from dynamicmatching.reporting import ENTRY_REGIMES, SANDBOX_LAYOUTS, load_mus
from dynamicmatching.specs import annual_years, specs
from dynamicmatching.stocks import couple_stock_latex, couple_stock_table


@st.cache_resource(show_spinner="Evaluating the historical path…")
def historical_fit(spec, checkpoint):
    name, _, masks, evaluate, _, _, years, train0, _, _, entry_spec, flows, kl, beta = specs[spec]
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        p, q, observed, ee, data = load_data(name, cpu)
        key = jax.random.split(jax.random.key(0))[1]
        theta, xi = load_model(spec, cpu, key, checkpoint=checkpoint)
        xi = xi.eval()
        tau, scale = callbacks(evaluate)
        entry = entry_spec[0](data)
        treated = [i for i, year in enumerate(years) if 2001 <= year <= 2008]
        start = 0 if train0 else treated[0]
        netflow = create_netflow(ee, observed, p, q, treated, train0, flows=flows)
        result = load_mus(xi, theta, p, q, observed, netflow, 1, cpu, tau, scale,
                          tuple(jnp.asarray(m) for m in masks), treated, years, CF.None_,
                          train0, 0, beta, entry=entry, kl=kl)
        stocks = couple_stock_table(observed, result[1], years, data["entry"]["population"], start)
        transitions = overallPQ(p, q, treated[0] - start, len(treated), len(years) - treated[-1] - 1)
        population, _, _, _ = entry(theta, transitions, incumbent_population)
    return stocks, result, (xi, theta, tau, population, netflow)


def show_fit(stocks, rates, spec):
    st.subheader("Married and cohabiting couples")
    st.caption(f"January counts. The model starts from the observed allocation in {stocks.index[0]}.")
    st.dataframe(stocks.style.format("{:,.0f}"))
    st.download_button("Download LaTeX table", couple_stock_latex(stocks, spec),
                       file_name=f"{spec}_couple_stocks.tex", mime="text/plain")
    if len(rates):
        st.subheader("Wedding probability among cohabiting couples (%)")
        annual = len(rates) == len(annual_years)
        labels = annual_years if annual else ENTRY_REGIMES
        entry = pd.DataFrame(100 * rates, index=labels, columns=["Data", "Model"])
        if annual:
            entry.index.name = "Year"
            st.line_chart(entry)
        else:
            st.table(entry.style.format("{:.2f}"))


def show_sandbox(years, start_year, layout, xi, theta, tau, population, netflow):
    year = st.sidebar.slider("Year", start_year, years[-1], start_year)
    dt = 1 / (years[-1] - years[0])
    t = jnp.asarray([[(year - years[0]) * dt]])
    margins = []
    for sex in ("Men", "Women"):
        u = st.sidebar.slider(f"{sex} in U (share of adults)", 0., .5, .25, step=.01)
        c = .5 - u
        if xi.ndim == 3:
            home = st.sidebar.slider(f"{sex} in CH (share of CH and CW)", 0., 1., .5, step=.01)
            margins.extend([u, c * home, c * (1 - home)])
        else:
            margins.extend([u, c])
    labels = layout["hdmu"]
    st.caption("Structural parameters   " + ", ".join(f"{x:.3f}" for x in np.asarray(theta)))
    for regime, col in enumerate(st.columns(2)):
        d = jnp.asarray([[float(regime)]])
        state = jnp.asarray([margins + [float(t.item()), float(regime)]])
        mu, value, logits = xi.policy(xi.params, state)
        nxt = choices(mu, t, d, population, entry_mass(mu, logits), netflow, dt, "cpu")
        with col:
            st.subheader(("High divorce costs", "Low divorce costs")[regime])
            st.write("Match surplus")
            st.dataframe(pd.DataFrame(np.asarray(tau(theta, t, d, "cpu")), index=labels, columns=labels))
            st.write("Matching allocation per 100 adults")
            st.dataframe(pd.DataFrame(100 * np.asarray(mu[0]), index=labels, columns=labels)
                         .style.background_gradient(cmap="Greys", axis=None).format("{:.2f}"))
            st.write("Next year's population shares")
            st.dataframe(pd.DataFrame(np.asarray(nxt[:, :-2]), columns=layout["hds"][:-2]), hide_index=True)
            st.metric("Value", f"{float(value.item()):.3f}")
            if logits.shape[-1]:
                st.metric("Wedding probability given UU", f"{float(jax.nn.sigmoid(logits).item()):.2%}")


def main():
    st.set_page_config(page_title="Dynamic matching", layout="wide")
    st.title("Dynamic matching")
    names = list(specs)
    spec = st.sidebar.selectbox("Specification", names, index=names.index("MSentryannualprop"))
    refresh = st.sidebar.button("Reload checkpoint")
    try:
        if refresh or st.session_state.get("loaded_spec") != spec:
            st.session_state.checkpoint = checkpoint_dir(spec)
            st.session_state.loaded_spec = spec
        checkpoint = st.session_state.checkpoint
        stocks, result, sandbox = historical_fit(spec, checkpoint)
    except (FileNotFoundError, HfHubHTTPError, LocalTokenNotFoundError) as exc:
        st.error(f"Could not load {spec}. {exc}")
        return
    st.sidebar.caption(f"Checkpoint {checkpoint.name[:8]}")
    view = st.sidebar.radio("View", ("Historical fit", "Matched processes", "Policy sandbox", "Raw matches"))
    years = specs[spec][6]
    layout = SANDBOX_LAYOUTS[specs[spec][0]]
    start_year = int(stocks.index[0])
    observed, fitted = result[:2]
    if view == "Historical fit":
        show_fit(stocks, result[-1], spec)
    elif view == "Policy sandbox":
        with jax.default_device(jax.devices("cpu")[0]):
            show_sandbox(years, start_year, layout, *sandbox)
    elif view == "Matched processes":
        start = years.index(start_year)
        st.caption("Solid lines show observed cells and dashed lines show the model. Shading marks the low-cost regime.")
        fig, _, _ = matched_process_plot(observed[start:], fitted[start:], stocks.index.to_numpy(),
                                         layout["cells"], layout["couples"], layout["singles"])
        st.pyplot(fig)
        plt.close(fig)
    else:
        year = st.slider("Year", start_year, years[-1], years[-1])
        labels = layout["hdmu"]
        for col, values, label in zip(st.columns(2), (observed, fitted), ("Observed", "Model")):
            mu = np.asarray(values[years.index(year)])
            with col:
                st.subheader(label)
                st.dataframe(pd.DataFrame(mu, index=labels, columns=labels))
                st.dataframe(pd.DataFrame({"Men": mu[:-1].sum(1), "Women": mu[:, :-1].sum(0)},
                                          index=labels[:-1]))


if __name__ == "__main__":
    main()
