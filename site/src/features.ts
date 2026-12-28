// The model's input vector, built exactly as src/etaline/features.py builds it.
// test/features.test.ts checks both against vectors exported from Python.

export interface Row {
  zone: string;
  distance_km: number;
  prep_minutes: number;
  items: number;
  raining: number;
  courier_load: number;
  weekend: number;
  zone_avg_minutes_7d: number;
  zone_orders_last_hour: number;
  hour_of_day: number;
}

const NUMERIC = [
  "distance_km", "prep_minutes", "items", "raining", "courier_load", "weekend",
  "zone_avg_minutes_7d", "zone_orders_last_hour",
] as const;

export function vector(row: Row, zones: string[]): number[] {
  const angle = (2 * Math.PI * row.hour_of_day) / 24;
  const v: number[] = NUMERIC.map((k) => Number(row[k]));
  v.push(Math.sin(angle), Math.cos(angle));
  if (!zones.includes(row.zone)) throw new Error(`unknown zone ${row.zone}`);
  for (const z of zones) v.push(z === row.zone ? 1 : 0);
  return v;
}

export interface ZoneHour { zone: string; hour: number; orders_per_hour: number; zone_avg_minutes_7d: number }

/** What the API looks up for a request: the zone's 7-day average and its usual load at that hour. */
export function lookup(profile: ZoneHour[], zone: string, hour: number) {
  const h = Math.floor(hour);
  const p = profile.find((r) => r.zone === zone && r.hour === h);
  const avg = profile.find((r) => r.zone === zone)?.zone_avg_minutes_7d ?? 30;
  return { zone_avg_minutes_7d: avg, zone_orders_last_hour: p?.orders_per_hour ?? 0 };
}
