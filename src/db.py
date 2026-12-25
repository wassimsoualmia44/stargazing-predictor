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


def load_locations(conn, csv_path="data/locations.csv"):
    """Copy the locations CSV into the locations table, skipping ones already there."""
    locs = pd.read_csv(csv_path)
    conn.executemany(
        "INSERT OR IGNORE INTO locations (name, latitude, longitude, bortle, timezone) VALUES (?, ?, ?, ?, ?)",
        locs[["name", "latitude", "longitude", "bortle", "timezone"]].itertuples(index=False, name=None),
    )
    conn.commit()


if __name__ == "__main__":
    conn = get_connection()
    create_tables(conn)
    load_locations(conn)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    print("Tables:", [t[0] for t in tables])
    print("Locations:", conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0])