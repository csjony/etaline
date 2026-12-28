-- Training features, one row per delivered order. BigQuery Standard SQL.
-- Point-in-time correct: every window looks only at orders delivered before this one was placed,
-- so the model never trains on information it wouldn't have at prediction time.
-- The dataset name in braces is filled in with the BigQuery dataset (or a local schema in tests).

WITH orders AS (
  SELECT
    order_id,
    created_at,
    zone,
    distance_km,
    prep_minutes,
    items,
    raining,
    courier_load,
    delivered_minutes,
    UNIX_SECONDS(created_at) AS ts
  FROM `{dataset}.orders`
  WHERE delivered_minutes IS NOT NULL
)
SELECT
  order_id,
  created_at,
  zone,
  distance_km,
  prep_minutes,
  items,
  IF(raining, 1, 0) AS raining,
  courier_load,
  EXTRACT(HOUR FROM created_at) + EXTRACT(MINUTE FROM created_at) / 60 AS hour_of_day,
  IF(EXTRACT(DAYOFWEEK FROM created_at) IN (1, 7), 1, 0) AS weekend,
  -- How long this zone's deliveries took over the last 7 days, skipping the last hour
  -- (orders still on the road then haven't been delivered yet).
  -- NULL until the zone has history; training skips those first rows.
  AVG(delivered_minutes) OVER (
    PARTITION BY zone ORDER BY ts RANGE BETWEEN 604800 PRECEDING AND 3600 PRECEDING
  ) AS zone_avg_minutes_7d,
  -- How busy the zone is right now.
  COUNT(*) OVER (PARTITION BY zone ORDER BY ts RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW) AS zone_orders_last_hour,
  delivered_minutes
FROM orders
ORDER BY created_at, order_id
