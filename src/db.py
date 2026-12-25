import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("stargazing.db")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

def get_connection(db_path=DB_PATH):
    """Open the database (creating the file if needed) with foreign keys switched on."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def create_tables(conn):
    """Run every CREATE TABLE statement in schema.sql."""
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()


# Columns added after the first version of the tables. CREATE TABLE IF NOT EXISTS skips
# tables that already exist, so older databases get these columns added here instead.
NEW_COLUMNS = [
    ("moon_nightly", "sun_min_alt", "REAL"),        # Day 3: how far below the horizon the Sun gets
    ("nightly_features", "sun_min_alt", "REAL"),
    ("user_ratings", "features_json", "TEXT"),      # Day 6: the inputs the app used, for retraining
]


def add_missing_columns(conn):
    """Add any column from NEW_COLUMNS that an older database doesn't have yet."""
    for table, column, sql_type in NEW_COLUMNS:
        existing = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
    conn.commit()


def load_locations(conn, csv_path="data/locations.csv"):
    """Copy the locations CSV into the locations table, skipping ones already there."""
    locs = pd.read_csv(csv_path)
    conn.executemany(
        "INSERT OR IGNORE INTO locations (name, latitude, longitude, bortle, timezone) VALUES (?, ?, ?, ?, ?)",
        locs[["name", "latitude", "longitude", "bortle", "timezone"]].itertuples(index=False, name=None),
    )
    conn.commit()


def prepare_database(conn):
    """Make sure every table, column and place exists. Safe to run again and again."""
    create_tables(conn)
    add_missing_columns(conn)
    load_locations(conn)


if __name__ == "__main__":
    conn = get_connection()
    prepare_database(conn)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    print("Tables:", [t[0] for t in tables])
    print("Locations:", conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0])