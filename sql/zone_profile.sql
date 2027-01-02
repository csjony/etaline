-- What the model needs to look up at serving time, per zone and hour: the latest 7-day average
-- delivery time and the usual number of orders in an hour. BigQuery Standard SQL.
WITH recent AS (
  SELECT *
  FROM `{dataset}.orders`
  WHERE created_at > TIMESTAMP_SUB((SELECT MAX(created_at) FROM `{dataset}.orders`), INTERVAL 7 DAY)
),
zones AS (
  SELECT zone, ROUND(AVG(delivered_minutes), 2) AS avg_minutes
  FROM recent
  GROUP BY zone
),
hourly AS (
  SELECT zone, EXTRACT(HOUR FROM created_at) AS hour, COUNT(*) AS orders
  FROM recent
  GROUP BY zone, hour
)
SELECT
  h.zone,
  h.hour,
  -- Over all seven days, so an hour that is usually quiet isn't judged by the one night it wasn't.
  ROUND(h.orders / 7, 2) AS orders_per_hour,
  z.avg_minutes AS zone_avg_minutes_7d
FROM hourly AS h
JOIN zones AS z ON z.zone = h.zone
ORDER BY h.zone, h.hour
