CREATE TABLE IF NOT EXISTS pjm_hourly_energy (
    timestamp_utc TIMESTAMPTZ PRIMARY KEY,
    balancing_authority VARCHAR(20) NOT NULL,
    forecast_mw DOUBLE PRECISION,
    demand_mw DOUBLE PRECISION,
    generation_mw DOUBLE PRECISION,
    interchange_mw DOUBLE PRECISION,
    has_missing_data BOOLEAN,
    interval_start_utc TIMESTAMPTZ,
    timestamp_local TIMESTAMPTZ,
    year INTEGER,
    month INTEGER,
    hour INTEGER,
    day_of_week VARCHAR(15),
    is_weekend BOOLEAN
);

CREATE INDEX IF NOT EXISTS idx_pjm_month
ON pjm_hourly_energy(month);

CREATE INDEX IF NOT EXISTS idx_pjm_hour
ON pjm_hourly_energy(hour);