-- Training features, one row per delivered order. BigQuery Standard SQL.
-- Point-in-time correct: every average looks only at orders delivered before this one was placed,
-- so the model never trains on information it wouldn't have at prediction time. Going by when an
-- order was placed isn't enough: one placed an hour ago may still be on the road.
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
),
-- Each order is two moments in its zone: it is placed, and later delivered.
moments AS (
  SELECT zone, ts, order_id, CAST(NULL AS FLOAT64) AS took, 1 AS placed
  FROM orders
  UNION ALL
  SELECT zone, ts + CAST(CEIL(delivered_minutes * 60) AS INT64) AS ts, CAST(NULL AS STRING) AS order_id,
         delivered_minutes AS took, 0 AS placed
  FROM orders
  WHERE delivered_minutes IS NOT NULL
),
history AS (
  SELECT
    order_id,
    -- How long this zone's deliveries took over the last 7 days, counting only finished ones.
    -- NULL until the zone has history; training skips those first rows.
    AVG(took) OVER (
      PARTITION BY zone ORDER BY ts RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
    ) AS zone_avg_minutes_7d,
    -- How many orders the zone took in the hour before this one. Every order counts, also those
    -- still on the road.
    COALESCE(SUM(placed) OVER (
      PARTITION BY zone ORDER BY ts RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
    ), 0) AS zone_orders_last_hour
  FROM moments
)
SELECT
  o.order_id,
  o.created_at,
  o.zone,
  o.distance_km,
  o.prep_minutes,
  o.items,
  IF(o.raining, 1, 0) AS raining,
  o.courier_load,
  EXTRACT(HOUR FROM o.created_at) + EXTRACT(MINUTE FROM o.created_at) / 60 AS hour_of_day,
  IF(EXTRACT(DAYOFWEEK FROM o.created_at) IN (1, 7), 1, 0) AS weekend,
  h.zone_avg_minutes_7d,
  h.zone_orders_last_hour,
  o.delivered_minutes
FROM orders AS o
JOIN history AS h ON h.order_id = o.order_id
WHERE o.delivered_minutes IS NOT NULL
ORDER BY o.created_at, o.order_id
