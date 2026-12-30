# PostgreSQL SQL Validation

## Current status

PostgreSQL tools and a working PostgreSQL database were not available in this local environment. The SQL queries below have **not been executed**.

The SQL files are syntax-reviewed starter queries for PostgreSQL, but execution results are not claimed.

## Setup

1. Install PostgreSQL and start a local PostgreSQL server.
2. Create a database and a table named `customers`.
3. Import `data/processed/customer_churn_prepared.csv`.
4. Use quoted identifiers for the IBM exact column names, for example `"Churn"`, `"Contract"`, `"MonthlyCharges"` and `"PaymentMethod"`.
5. Run `sql/telco_churn_analysis.sql` for the IBM-specific queries.
6. Run `sql/churn_analysis.sql` only after adjusting its lowercase identifiers to match your import.

## Import note

The prepared CSV has 7,043 rows and exact target column `Churn`. A CSV import tool may:

- Preserve quoted identifiers exactly.
- Lowercase unquoted identifiers.
- Change column names.
- Convert empty `TotalCharges` values to null.

If the import tool lowercases identifiers, update the SQL identifiers before execution.

## Queries not executed

All queries in:

- `sql/telco_churn_analysis.sql`
- `sql/churn_analysis.sql`

were not executed because no working PostgreSQL database or `psql`/PostgreSQL tools were available.

No SQL execution results are claimed.
