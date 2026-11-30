"""Predictors used by every model in the comparison."""

# Customer information considered in the assignment's Q3 snapshot
NUMERIC = [
    "Age", "Number of Dependents", "Number of Referrals", "Tenure in Months",
    "Avg Monthly Long Distance Charges", "Avg Monthly GB Download", "Monthly Charge",
]

CATEGORICAL = [
    "Gender", "Married", "Phone Service", "Multiple Lines", "Internet Service",
    "Internet Type", "Online Security", "Online Backup", "Device Protection Plan",
    "Premium Tech Support", "Streaming TV", "Streaming Movies", "Streaming Music",
    "Unlimited Data", "Contract", "Paperless Billing", "Payment Method",
]

FEATURES = NUMERIC + CATEGORICAL

# These columns give away the outcome or have uncertain timing
EXCLUDED = [
    "Customer ID", "Customer Status", "Churn Value", "Churn Label",
    "Churn Score", "Churn Category", "Churn Reason", "Satisfaction Score", "CLTV",
    "Offer", "Total Charges", "Total Refunds", "Total Extra Data Charges",
    "Total Long Distance Charges", "Total Revenue",
]


def make_xy(df):
    """ Target: 1 = churned, 0 = stayed"""
    X = df[FEATURES].copy()
    y = df["Customer Status"].eq("Churned").astype(int)
    return X, y
