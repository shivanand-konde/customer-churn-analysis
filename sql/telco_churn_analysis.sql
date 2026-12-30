-- Queries for the IBM Telco Customer Churn sample.
-- Import the prepared CSV into a PostgreSQL table named customers.
-- If your import tool changes column names, update the identifiers below.

-- 1. Overall churn counts and rate
SELECT
    COUNT(*) AS total_customers,
    COUNT(*) FILTER (WHERE "Churn" = 'Yes') AS churned_customers,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE "Churn" = 'Yes') / NULLIF(COUNT(*), 0),
        2
    ) AS churn_rate_percent
FROM customers;

-- 2. Churn by contract type
SELECT
    "Contract",
    COUNT(*) AS customer_count,
    COUNT(*) FILTER (WHERE "Churn" = 'Yes') AS churned_customers,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE "Churn" = 'Yes') / NULLIF(COUNT(*), 0),
        2
    ) AS churn_rate_percent
FROM customers
GROUP BY "Contract"
ORDER BY churn_rate_percent DESC;

-- 3. Average monthly charges by churn status
SELECT
    "Churn",
    ROUND(AVG("MonthlyCharges")::numeric, 2) AS average_monthly_charges
FROM customers
GROUP BY "Churn";

-- 4. Churn by tenure group
SELECT
    CASE
        WHEN "tenure" < 12 THEN '0-11 months'
        WHEN "tenure" < 24 THEN '12-23 months'
        WHEN "tenure" < 48 THEN '24-47 months'
        ELSE '48+ months'
    END AS tenure_group,
    COUNT(*) AS customer_count,
    COUNT(*) FILTER (WHERE "Churn" = 'Yes') AS churned_customers,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE "Churn" = 'Yes') / NULLIF(COUNT(*), 0),
        2
    ) AS churn_rate_percent
FROM customers
GROUP BY tenure_group
ORDER BY MIN("tenure");

-- 5. Churn by payment method
SELECT
    "PaymentMethod",
    COUNT(*) AS customer_count,
    COUNT(*) FILTER (WHERE "Churn" = 'Yes') AS churned_customers
FROM customers
GROUP BY "PaymentMethod"
ORDER BY churned_customers DESC;
