# Data Audit — Key Checks

- Input tables: demographics, location, population, services and status.
- Primary customer key is `Customer ID`; population joins through `Zip Code`.
- Joined table: 7,043 rows × 53 columns; no duplicate customer IDs.
- Status: 4,720 Stayed; 1,869 Churned; 454 Joined.
- Core sample: 6,589 customers, 28.37% churn.
- `None` is a valid `Offer` or `Internet Type` category.
- Zero Pandas nulls, but 4,720 empty-string churn categories and reasons in Stayed customers.
- `Satisfaction Score` nearly separates the classes and has unknown observation timing.
- Age generates `Under 30` and `Senior Citizen`; other redundant flags are documented in the source guide.
- Model excludes target derivatives, churn reasons, existing Churn Score, Satisfaction Score, CLTV, Offer and cumulative billing totals.

See `notebooks/01_data_audit.py` and `src/data.py` for executable checks. The intended unit of analysis remains one customer.
