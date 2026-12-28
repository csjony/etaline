-- What the model needs to look up at serving time, per zone and hour: the latest 7-day average
-- delivery time and the usual number of orders in an hour. BigQuery Standard SQL.
WITH recent AS (
  SELECT *
  FROM `{dataset}.orders`
  WHERE created_at >= TIMESTAMP_SUB((SELECT MAX(created_at) FROM `{dataset}.orders`), INTERVAL 7 DAY)
),
hourly AS (
  SELECT zone, EXTRACT(HOUR FROM created_at) AS hour, DATE(created_at) AS day, COUNT(*) AS orders
  FROM recent
  GROUP BY zone, hour, day
)
SELECT
  h.zone,
  h.hour,
  ROUND(AVG(h.orders), 2) AS orders_per_hour,
  ANY_VALUE(z.avg_minutes) AS zone_avg_minutes_7d
FROM hourly AS h
JOIN (SELECT zone, ROUND(AVG(delivered_minutes), 2) AS avg_minutes FROM recent GROUP BY zone) AS z USING (zone)
GROUP BY h.zone, h.hour
ORDER BY h.zone, h.hour
