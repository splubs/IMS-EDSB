# Data audit

- Five tables: demographics, location, population, services, status.
- Customer tables join on `Customer ID`; population joins on `Zip Code` (1,671 ZIPs, no duplicates).
- Joined table: 7,043 rows x 53 columns, one row per customer.
- Status: 4,720 Stayed, 1,869 Churned, 454 Joined. Modeling sample: 6,589 customers, 28.4% churn.
- `None` is a real value in `Offer` (3,877) and `Internet Type` (1,526); read with `keep_default_na=False`.
- No pandas nulls. Churn Category and Churn Reason are empty strings for the 4,720 Stayed customers.
- Satisfaction 1-2 occurs only for Churned, 4-5 only for Stayed.
- Total Revenue = Total Charges - Total Refunds + Extra Data + Long Distance in every row.
- Under 30, Senior Citizen, Dependents and Referred a Friend are exact derivations.

Every column's decision: `column_decisions.md`. Checks: `src/data.py`, `tests/test_data.py`,
`notebooks/01_data_audit.py`.
