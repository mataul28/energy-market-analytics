-- ==========================================
-- PJM ENERGY MARKET ANALYTICS 2025
-- Source: U.S. EIA Form 930
-- ==========================================


-- 1. Key Performance Indicators

SELECT
    COUNT(*) AS total_records,
    COUNT(demand_mw) AS valid_records,
    ROUND(AVG(demand_mw)::NUMERIC, 2)
        AS avg_demand_mw,
    MAX(demand_mw) AS peak_demand_mw,
    MIN(demand_mw) AS minimum_demand_mw
FROM pjm_hourly_energy;


-- 2. Top 10 Peak Demand Hours
-- Window Function

SELECT
    timestamp_local AT TIME ZONE 'America/New_York'
        AS local_time_et,
    demand_mw,
    forecast_mw,
    DENSE_RANK() OVER (
        ORDER BY demand_mw DESC
    ) AS demand_rank
FROM pjm_hourly_energy
WHERE demand_mw IS NOT NULL
ORDER BY demand_mw DESC, timestamp_utc
LIMIT 10;


-- 3. Forecast Accuracy
-- Common Table Expression (CTE)

WITH forecast_errors AS (
    SELECT
        demand_mw,
        forecast_mw,
        demand_mw - forecast_mw AS error_mw
    FROM pjm_hourly_energy
    WHERE demand_mw IS NOT NULL
      AND forecast_mw IS NOT NULL
)

SELECT
    COUNT(*) AS paired_observations,

    ROUND(AVG(error_mw)::NUMERIC, 2)
        AS mean_bias_mw,

    ROUND(AVG(ABS(error_mw))::NUMERIC, 2)
        AS mae_mw,

    ROUND(
        SQRT(AVG(POWER(error_mw, 2)))::NUMERIC,
        2
    ) AS rmse_mw,

    ROUND(
        AVG(
            ABS(error_mw) / NULLIF(demand_mw, 0)
        )::NUMERIC * 100,
        2
    ) AS mape_pct

FROM forecast_errors;


-- 4. Hourly Demand Ramp Analysis
-- LAG Window Function

WITH demand_changes AS (
    SELECT
        timestamp_utc,
        timestamp_local,
        demand_mw,

        LAG(timestamp_utc) OVER (
            ORDER BY timestamp_utc
        ) AS previous_timestamp,

        LAG(demand_mw) OVER (
            ORDER BY timestamp_utc
        ) AS previous_demand

    FROM pjm_hourly_energy
)

SELECT
    timestamp_local AT TIME ZONE 'America/New_York'
        AS local_time_et,
    demand_mw,
    previous_demand,
    demand_mw - previous_demand AS ramp_mw

FROM demand_changes
WHERE demand_mw IS NOT NULL
  AND previous_demand IS NOT NULL
  AND timestamp_utc - previous_timestamp
      = INTERVAL '1 hour'

ORDER BY ramp_mw DESC
LIMIT 10;


-- 5. Historical High-Demand Hours
-- 95th Percentile Threshold

WITH demand_threshold AS (
    SELECT
        PERCENTILE_CONT(0.95)
        WITHIN GROUP (ORDER BY demand_mw)
        AS threshold_mw
    FROM pjm_hourly_energy
    WHERE demand_mw IS NOT NULL
)

SELECT
    month,
    COUNT(*) AS high_demand_hours,
    ROUND(AVG(demand_mw)::NUMERIC, 2)
        AS avg_demand_mw,
    MAX(demand_mw) AS peak_demand_mw

FROM pjm_hourly_energy
CROSS JOIN demand_threshold
WHERE demand_mw >= threshold_mw

GROUP BY month
ORDER BY high_demand_hours DESC;