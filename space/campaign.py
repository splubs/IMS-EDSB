"""Prioritize a limited number of existing customers for retention outreach."""

from pathlib import Path
import math
import tempfile

import gradio as gr
import pandas as pd
import plotly.graph_objects as go


HERE = Path(__file__).resolve().parent
METRICS = pd.read_csv(HERE / "campaign_metrics.csv")


def score_customers(portfolio, capacity_pct, model, info):
    """Return the highest-risk eligible customers, without using outcome labels."""
    features = info["features"]
    required = ["Customer ID"] + features
    missing = [name for name in required if name not in portfolio.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if portfolio.empty:
        raise ValueError("The customer file is empty.")
    if len(portfolio) > 10000:
        raise ValueError("This demo supports at most 10,000 customers per file.")
    if portfolio["Customer ID"].astype(str).str.strip().eq("").any():
        raise ValueError("Every customer needs a Customer ID.")
    if portfolio["Customer ID"].duplicated().any():
        raise ValueError("Customer ID must be unique.")

    # Do not recommend contacts for customers already marked as churned.
    if "Customer Status" in portfolio.columns:
        allowed = {"Active", "Current", "Stayed", "In Service"}
        if not portfolio["Customer Status"].isin(allowed).all():
            raise ValueError("Upload only active customers; remove Churned and Joined rows.")

    inputs = portfolio[features].copy()
    for name in info["numeric"]:
        inputs[name] = pd.to_numeric(inputs[name], errors="coerce")
        bounds = info["defaults"][name]
        if inputs[name].isna().any() or not inputs[name].between(bounds["min"], bounds["max"]).all():
            raise ValueError(f"Invalid values in {name}.")
    for name in info["categorical"]:
        choices = info["defaults"][name]["choices"]
        if not inputs[name].isin(choices).all():
            raise ValueError(f"Invalid values in {name}. Expected: {', '.join(choices)}")

    wrong_type = ((inputs["Internet Service"] == "No") & (inputs["Internet Type"] != "None")) | (
        (inputs["Internet Service"] == "Yes") & (inputs["Internet Type"] == "None")
    )
    if wrong_type.any():
        raise ValueError("Internet Service and Internet Type are inconsistent.")

    scores = model.predict_proba(inputs)[:, 1]
    ranked = pd.DataFrame({
        "Customer ID": portfolio["Customer ID"].astype(str),
        "City": portfolio["City"].astype(str) if "City" in portfolio else "Not provided",
        "Contract": inputs["Contract"],
        "Monthly Charge": inputs["Monthly Charge"],
        "Estimated churn risk (%)": 100 * scores,
    })
    ranked = ranked.sort_values("Estimated churn risk (%)", ascending=False, kind="stable")
    ranked = ranked.reset_index(drop=True)
    ranked["Estimated churn risk (%)"] = ranked["Estimated churn risk (%)"].round(1)
    ranked.insert(0, "Rank", ranked.index + 1)
    contacts = max(1, math.ceil(len(ranked) * float(capacity_pct) / 100))
    return ranked.head(contacts).copy(), contacts, len(ranked)


def make_chart(capacity_pct):
    """Compare precision at each contact capacity with a random-contact baseline."""
    data = METRICS[METRICS["Capacity (%)"] <= 50]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["Capacity (%)"], y=100 * data["Precision at K"],
                             name="Risk ranking (Q3 holdout)", mode="lines",
                             line=dict(color="#126574", width=3)))
    fig.add_trace(go.Scatter(x=data["Capacity (%)"], y=100 * data["Random benchmark"],
                             name="Random selection", mode="lines",
                             line=dict(color="#A8B3BB", dash="dash", width=2)))
    selected = METRICS.loc[METRICS["Capacity (%)"] == int(capacity_pct)].iloc[0]
    fig.add_trace(go.Scatter(x=[int(capacity_pct)], y=[100 * selected["Precision at K"]],
                             name="Selected capacity", mode="markers",
                             marker=dict(color="#D37D33", size=12)))
    fig.update_layout(title="Holdout: observed churn in contacted customers", height=330,
                      xaxis_title="Contact capacity (% of customers)",
                      yaxis_title="Observed churn rate in selected group (%)",
                      yaxis=dict(range=[0, 105]), margin=dict(l=25, r=20, t=55, b=35),
                      plot_bgcolor="white", legend=dict(orientation="h", y=-0.35))
    return fig, selected


def campaign_interface(model, info):
    """Add the planner as a tab inside the existing Gradio Blocks app."""
    with gr.Tab("Retention campaign planner"):
        gr.Markdown("""### Prioritize customers within a limited contact capacity
        Upload a CSV of **currently active customers** with `Customer ID` and the model's
        24 input columns. City is optional. This demo ranks risk; it does not predict
        which customers will respond to a retention offer.
        
        **Try the included anonymized Q3 example first. Do not upload personal customer
        information to a public demo Space.**""")
        with gr.Row():
            with gr.Column(scale=3):
                file = gr.File(label="Active customer portfolio (CSV)", file_types=[".csv"], type="filepath")
                capacity = gr.Slider(1, 50, value=10, step=1, label="Available contact capacity (%)")
                run = gr.Button("Prioritize customers", variant="primary")
                gr.Examples(examples=[[str(HERE / "demo_customers.csv"), 10]],
                            inputs=[file, capacity], label="Example: anonymized Q3 customers")
            with gr.Column(scale=4):
                summary = gr.Markdown("### Upload a portfolio to calculate the contact list.")
                download = gr.File(label="Download prioritized customer list (CSV)")
        ranked_table = gr.Dataframe(label="Customers to contact first", interactive=False)
        plot = gr.Plot(label="Evidence from the reserved Q3 holdout")
        note = gr.Markdown()

        def run_campaign(upload, pct):
            if upload is None:
                raise gr.Error("Please upload a CSV or choose the example.")
            try:
                portfolio = pd.read_csv(upload, keep_default_na=False, dtype={"Customer ID": str})
                top, contacted, total = score_customers(portfolio, pct, model, info)
            except (ValueError, KeyError) as error:
                raise gr.Error(str(error)) from error
            fig, holdout = make_chart(pct)
            summary_md = (f"### Contact {contacted:,} of {total:,} customers ({pct:g}%)\n"
                          f"**Holdout Precision@{pct:g}%:** {holdout['Precision at K']:.1%} · "
                          f"**Lift@{pct:g}%:** {holdout['Lift at K']:.2f}× · "
                          f"**Recall@{pct:g}%:** {holdout['Recall at K']:.1%}")
            output_file = Path(tempfile.mkdtemp(prefix="telco_campaign_")) / "priority_contacts.csv"
            top.to_csv(output_file, index=False)
            disclaimer = ("*Holdout metrics measure ranking of past Q3 churn, not outcomes "
                          "of a future campaign. The upload is assumed to contain active customers. "
                          "The contact ranking is not an estimate of treatment effect.*")
            return summary_md, str(output_file), top, fig, disclaimer

        run.click(fn=run_campaign, inputs=[file, capacity],
                  outputs=[summary, download, ranked_table, plot, note])
