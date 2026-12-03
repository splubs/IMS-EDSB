"""A small Gradio demo for the fitted Telco churn model."""
from pathlib import Path
import json

import gradio as gr
import pandas as pd
import plotly.express as px
from catboost import CatBoostClassifier
from campaign import campaign_interface

# Load the model and the input definitions once.
HERE = Path(__file__).resolve().parent
INFO = json.loads((HERE / "model_info.json").read_text(encoding="utf-8"))
FEATURES = INFO["features"]
MODEL = CatBoostClassifier()
MODEL.load_model(str(HERE / "best_model.cbm"))

# ZeroGPU requires a decorated function, even for a CPU-only model.
# The real prediction runs on CPU and does not request GPU time.
try:
    import spaces
except ImportError:
    spaces = None
if spaces is not None:
    @spaces.GPU
    def zerogpu_ready():
        return True


def predict(*values):
    """Estimate Q3 churn status from the selected customer fields."""
    customer = dict(zip(FEATURES, values[:len(FEATURES)]))

    # Validate values before passing the row to CatBoost.
    for name in INFO["numeric"]:
        if customer[name] is None:
            raise gr.Error(f"Please enter {name}.")
        customer[name] = float(customer[name])
        limits = INFO["defaults"][name]
        if not limits["min"] <= customer[name] <= limits["max"]:
            raise gr.Error(f"{name} must be between {limits['min']:g} and {limits['max']:g}.")
    for name in INFO["categorical"]:
        if customer[name] not in INFO["defaults"][name]["choices"]:
            raise gr.Error(f"Please select a valid {name}.")

    # Avoid internally inconsistent service combinations.
    if customer["Internet Service"] == "No" and customer["Internet Type"] != "None":
        raise gr.Error("Internet Type must be None when Internet Service is No.")
    if customer["Internet Service"] == "Yes" and customer["Internet Type"] == "None":
        raise gr.Error("Select an Internet Type for an internet customer.")

    row = pd.DataFrame([customer], columns=FEATURES)
    probability = float(MODEL.predict_proba(row)[0, 1])
    reference = INFO["baseline_churn_rate"]

    # A simple percentage and bars are clearer than a decorative gauge.
    current = 100 * probability
    base = 100 * reference
    result_html = f"""
    <div class="result-card">
      <div class="eyebrow">ESTIMATED CHURN SCORE</div>
      <div class="big-number">{current:.1f}<span>%</span></div>
      <p>Model estimate for the supplied customer profile</p>
      <div class="bar-label">Selected customer <b>{current:.1f}%</b></div>
      <div class="track"><div class="fill" style="width:{current:.1f}%"></div></div>
      <div class="bar-label">Observed Q3 churn rate <b>{base:.1f}%</b></div>
      <div class="track"><div class="fill reference" style="width:{base:.1f}%"></div></div>
      <small>Retrospective Q3 model · not a validated future churn forecast</small>
    </div>"""

    # Compare contract values while keeping other features unchanged.
    contracts = ["Month-to-Month", "One Year", "Two Year"]
    scenarios = pd.DataFrame([customer.copy() for _ in contracts], columns=FEATURES)
    scenarios["Contract"] = contracts
    estimates = MODEL.predict_proba(scenarios)[:, 1] * 100
    comparison = pd.DataFrame({
        "Contract": contracts,
        "Estimated churn (%)": estimates.round(1),
        "Difference (pp)": (estimates - current).round(1),
    })
    return result_html, comparison


# Report the strongest global model drivers, not customer-specific effects.
# Global importance is descriptive, not a customer-specific explanation.
drivers = pd.read_csv(HERE / "feature_importance.csv").head(7)
driver_plot = px.bar(drivers.iloc[::-1], x="Importance", y="Feature", orientation="h",
                     text="Importance", color_discrete_sequence=["#314958"])
driver_plot.update_traces(texttemplate="%{text:.1f}", textposition="outside")
driver_plot.update_layout(showlegend=False, height=325, margin=dict(l=20,r=50,t=15,b=35),
                          xaxis_title="Relative importance", yaxis_title="", plot_bgcolor="white")


CSS = """
.gradio-container {max-width: 1240px !important; margin: auto !important;}
.hero {padding: 24px 28px; border-radius: 16px; background: linear-gradient(105deg,#10283f,#125d68); color: white; margin-bottom: 14px;}
.hero h1 {color: white !important; margin: 0; font-size: 29px; font-weight: 700;}
.hero p {color: #d6e8ea; margin: 8px 0 0; font-size: 14px;}
.result-card {padding: 24px; border: 1px solid #dbe5ea; border-radius: 14px; background: white;}
.eyebrow {font-size: 11px; font-weight: 700; letter-spacing: 2px; color: #42616b;}
.big-number {font-size: 66px; font-weight: 750; letter-spacing: -3px; color: #163c54; line-height: 1.25;}
.big-number span {font-size: 28px; letter-spacing: 0;}
.result-card p {color: #657b86; font-size: 13px; margin: 0 0 22px;}
.bar-label {display: flex; justify-content: space-between; margin: 12px 0 5px; font-size: 12px; color: #516770;}
.track {width: 100%; height: 11px; background: #e9eff2; border-radius: 10px; overflow: hidden;}
.fill {height: 100%; background: #087e86; border-radius: 10px;}
.fill.reference {background: #a8b7c0;}
.result-card small {display: block; font-size: 11px; color: #687d87; margin-top: 18px;}
"""


def number(name, step=1):
    spec = INFO["defaults"][name]
    return gr.Number(label=name, value=spec["default"], minimum=spec["min"], maximum=spec["max"], precision=0 if step == 1 else 2)


def choice(name):
    spec = INFO["defaults"][name]
    return gr.Dropdown(choices=spec["choices"], value=spec["default"], label=name)


with gr.Blocks(title="Telco Retention Intelligence") as demo:
    gr.HTML("""<div class="hero"><h1>Telco Retention Intelligence</h1>
    <p>Customer churn classification · NOVA IMS Enterprise Data Science Bootcamp · Q3 sample</p></div>""")

    # Rank customers before exploring individual predictions.
    campaign_interface(MODEL, INFO)

    with gr.Tab("Customer prediction"):
        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("### Customer profile")
                with gr.Row():
                    age = number("Age")
                    gender = choice("Gender")
                with gr.Row():
                    dependents = number("Number of Dependents")
                    referrals = number("Number of Referrals")
                with gr.Row():
                    tenure = number("Tenure in Months")
                    monthly_charge = number("Monthly Charge", step=0.01)
                with gr.Row():
                    contract = choice("Contract")
                    city = gr.Textbox(value="Los Angeles", label="City (context only)", info="City is not used by the model")

                with gr.Accordion("More customer details", open=False):
                    gr.Markdown("#### Billing and personal details")
                    with gr.Row():
                        long_distance = number("Avg Monthly Long Distance Charges", step=0.01)
                        download = number("Avg Monthly GB Download", step=0.01)
                        married = choice("Married")
                    with gr.Row():
                        phone = choice("Phone Service")
                        lines = choice("Multiple Lines")
                        paperless = choice("Paperless Billing")
                    with gr.Row():
                        internet = choice("Internet Service")
                        internet_type = choice("Internet Type")
                        payment = choice("Payment Method")
                    gr.Markdown("#### Subscribed services")
                    with gr.Row():
                        security = choice("Online Security")
                        backup = choice("Online Backup")
                        protection = choice("Device Protection Plan")
                    with gr.Row():
                        support = choice("Premium Tech Support")
                        tv = choice("Streaming TV")
                        movies = choice("Streaming Movies")
                    with gr.Row():
                        music = choice("Streaming Music")
                        unlimited = choice("Unlimited Data")
            with gr.Column(scale=4):
                gr.Markdown("### Prediction")
                result = gr.HTML()
                gr.Markdown("### Contract scenario comparison")
                scenario = gr.Dataframe(interactive=False, wrap=True)
                gr.Markdown("*What-if scores hold other fields constant. They do not measure the causal effect of changing a contract.*")

        # Keep inputs in the exact order expected by the fitted model.
        inputs = [age, dependents, referrals, tenure, long_distance, download, monthly_charge,
                  gender, married, phone, lines, internet, internet_type, security, backup,
                  protection, support, tv, movies, music, unlimited, contract, paperless, payment, city]
        gr.on(triggers=[item.change for item in inputs], fn=predict,
              inputs=inputs, outputs=[result, scenario], show_progress="hidden", queue=False)
        demo.load(fn=predict, inputs=inputs, outputs=[result, scenario], queue=False)

    with gr.Tab("Model evidence"):
        gr.Markdown("### Validation results | the selected model led on PR-AUC")
        comparison = pd.read_csv(HERE / "validation_models.csv")
        fields = ["Model", "PR_AUC", "ROC_AUC", "Precision_at_10pct", "Lift_at_10pct"]
        gr.Dataframe(value=comparison[fields].round(3), interactive=False)
        gr.Markdown("### Main predictors | global CatBoost importance")
        gr.Plot(value=driver_plot)
        gr.Markdown("*Importance describes model use of each variable, not a causal impact or a local explanation.*")
        gr.Markdown("### Reserved test result")
        holdout = pd.read_csv(HERE / "holdout_selected_model.csv")
        gr.Dataframe(value=holdout[fields].round(3), interactive=False)
        gr.Markdown("""**What the app can and cannot say**
        
        - The model ranks customers in the supplied end-of-Q3 snapshot.
        - The dataset does not contain earlier snapshots or future churn outcomes.
        - The probability should not be interpreted as a validated future churn forecast.
        - A high churn score does not prove that a customer will respond to a retention offer.
        - Age and Gender are used in the academic model; real deployment requires a fairness review.
        """)

if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Soft())
