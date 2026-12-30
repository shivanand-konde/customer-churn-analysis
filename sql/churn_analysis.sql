-- Starter SQL for customer churn analysis.
-- Adjust table and column names to match your imported dataset.
-- Assumed table: customers
-- Assumed churn field: churn (values such as 'Yes'/'No').

-- 1. Inspect the data
SELECT *
FROM customers
LIMIT 20;

-- 2. Total customers and churned customers
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN LOWER(CAST(churn AS TEXT)) IN ('yes', 'true', '1') THEN 1 ELSE 0 END)
        AS churned_customers
FROM customers;

-- 3. Overall churn rate (percentage)
SELECT
    ROUND(
        100.0 * SUM(CASE
            WHEN LOWER(CAST(churn AS TEXT)) IN ('yes', 'true', '1') THEN 1
            ELSE 0
        END) / NULLIF(COUNT(*), 0),
        2
    ) AS churn_rate_percent
FROM customers;

-- 4. Churn by contract type (rename contract as needed)
SELECT
    contract,
    COUNT(*) AS customer_count,
    SUM(CASE WHEN LOWER(CAST(churn AS TEXT)) IN ('yes', 'true', '1') THEN 1 ELSE 0 END)
        AS churned_customers
FROM customers
GROUP BY contract
ORDER BY customer_count DESC;

-- 5. Average monthly charges by churn status (rename monthly_charges as needed)
SELECT
    churn,
    ROUND(AVG(monthly_charges), 2) AS average_monthly_charges
FROM customers
GROUP BY churn
ORDER BY churn;
