# Business brief

**Stakeholder:** Head of Customer Retention.

**Decision:** with a budget that covers about 10% of customers, who do we contact, in what
order, and with what offer?

**Data:** five course tables, one row per customer. Stayed vs Churned; Joined excluded.

**Output:** a contact list ordered by expected loss (P(churn) x CLTV) and cut at the budget,
with a suggested action per risk/value segment.

**Measures:** PR-AUC and calibration against the existing IBM Churn Score; churned CLTV reached
within the budget. Later, the save rate from a pilot with a control group.

**Open question:** how persuadable are customers who are almost certain to leave? The answer
changes the best ordering, and only a pilot can give it.
