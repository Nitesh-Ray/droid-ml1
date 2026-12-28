"""Create and populate data/sms_spam.db (SQLite) from data/sms_spam.csv.

Uses only Python's standard library (`sqlite3` and `csv`).
Run: python3 db/load_sqlite.py
"""

import csv
import os
import sqlite3

DB_PATH = os.path.join("data", "sms_spam.db")
CSV_PATH = os.path.join("data", "sms_spam.csv")
SCHEMA_PATH = os.path.join("db", "sqlite_schema.sql")


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Run `python3 src/ml_proj/sms_spam_pure.py` first."
        )

    os.makedirs("data", exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            conn.executescript(f.read())

        inserted = 0
        with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO messages (label, text) VALUES (?, ?)",
                    (int(row["label"]), row["text"]),
                )
                inserted += cur.rowcount

        total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        spam = conn.execute("SELECT COUNT(*) FROM messages WHERE label = 1").fetchone()[0]
        ham = total - spam

    print(f"SQLite DB ready: {DB_PATH}")
    print(f"Inserted {inserted} new rows | Total: {total} (HAM={ham}, SPAM={spam})")


if __name__ == "__main__":
    main()
