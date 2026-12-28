-- PostgreSQL schema for SMS Spam Detection (ml-proj)
-- Usage: psql -U <user> -d <database> -f db/postgres_schema.sql

CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    label SMALLINT NOT NULL CHECK (label IN (0, 1)), -- 0 = ham, 1 = spam
    text TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_runs (
    id SERIAL PRIMARY KEY,
    model_name TEXT NOT NULL,
    accuracy DOUBLE PRECISION,
    precision DOUBLE PRECISION,
    recall DOUBLE PRECISION,
    f1 DOUBLE PRECISION,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    input_text TEXT NOT NULL,
    predicted_label SMALLINT NOT NULL CHECK (predicted_label IN (0, 1)),
    spam_probability DOUBLE PRECISION,
    model_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_label ON messages(label);
CREATE INDEX IF NOT EXISTS idx_predictions_label ON predictions(predicted_label);

-- Bulk import CSV (run in psql):
-- \copy messages (label, text) FROM 'data/sms_spam.csv' WITH (FORMAT csv, HEADER true);
--
-- Example queries:
-- SELECT label, COUNT(*) FROM messages GROUP BY label;
-- SELECT * FROM model_runs ORDER BY f1 DESC;
