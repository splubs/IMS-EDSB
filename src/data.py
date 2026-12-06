"""Read and join the five original Telco tables."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
NAMES = ["demographics", "location", "population", "services", "status"]


def load_tables():
    """Read the five source workbooks, keeping 'None' and ZIP codes as text."""
    tables = {}
    for name in NAMES:
        path = RAW / f"Telco_customer_churn_{name}.xlsx"
        dtype = {"Zip Code": str} if name in ("location", "population") else None
        tables[name] = pd.read_excel(path, keep_default_na=False, dtype=dtype)
    return tables


def validate_tables(tables):
    """Stop if keys are duplicated, missing or do not match across tables."""
    keys = ["demographics", "location", "services", "status"]
    for name in keys:
        if tables[name]["Customer ID"].duplicated().any():
            raise ValueError(f"Duplicate Customer ID in {name}")
        if tables[name]["Customer ID"].eq("").any():
            raise ValueError(f"Missing Customer ID in {name}")

    if tables["population"]["Zip Code"].duplicated().any():
        raise ValueError("Duplicate Zip Code in population")

    # the four customer tables must hold exactly the same customers
    reference = set(tables["demographics"]["Customer ID"])
    for name in keys[1:]:
        if set(tables[name]["Customer ID"]) != reference:
            raise ValueError(f"Different Customer IDs in {name}")

    if not set(tables["location"]["Zip Code"]).issubset(set(tables["population"]["Zip Code"])):
        raise ValueError("Missing ZIP codes in population table")
    if not all(tables[name]["Quarter"].eq("Q3").all() for name in ["services", "status"]):
        raise ValueError("Unexpected quarter label")


def load_customers():
    """Join the five tables and check we still have one row per customer."""
    t = load_tables()
    validate_tables(t)
    df = t["demographics"]
    for name in ["location", "services"]:
        df = df.merge(t[name].drop(columns="Count"), on="Customer ID", validate="one_to_one")
    df = df.merge(t["status"].drop(columns=["Count", "Quarter"]),
                  on="Customer ID", validate="one_to_one")
    df = df.merge(t["population"].drop(columns="ID"),
                  on="Zip Code", validate="many_to_one")
    if len(df) != len(t["demographics"]):
        raise ValueError("The join changed the number of customers")
    return df


def load_core_population():
    """Stayed and Churned only; Joined customers are outside the brief."""
    df = load_customers()
    return df[df["Customer Status"].isin(["Churned", "Stayed"])].copy()


if __name__ == "__main__":
    df = load_customers()
    print("Customers:", len(df), "| Columns:", df.shape[1])
    print(df["Customer Status"].value_counts().to_string())
