import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple

# Store the SQLite database neatly inside SalesCast_AI/data/salescast.db
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "salescast.db"


def get_db_connection() -> sqlite3.Connection:
    """Open a SQLite connection that lets us access columns by name (like a dict)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the users and uploads tables if they do not already exist."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                file_size_kb REAL NOT NULL,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                date_range TEXT NOT NULL,
                total_sales REAL NOT NULL,
                quality_status TEXT NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )
        conn.commit()


def create_user(full_name: str, email: str, password_hash: str) -> Tuple[bool, Optional[str]]:
    """
    Insert a new user into the database.
    Returns (True, None) on success, or (False, error_message) if the email already exists.
    """
    try:
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (full_name.strip(), email.strip().lower(), password_hash),
            )
            conn.commit()
        return True, None
    except sqlite3.IntegrityError:
        return False, "An account with this email address already exists."


def get_user_by_email(email: str) -> Optional[sqlite3.Row]:
    """Fetch a single user record by email address, or None if not found."""
    with get_db_connection() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    return user


def record_upload(
    user_id: int,
    original_filename: str,
    stored_filename: str,
    file_size_kb: float,
    row_count: int,
    col_count: int,
    date_range: str,
    total_sales: float,
    quality_status: str,
) -> int:
    """Save metadata about a validated CSV/Excel upload and return its new record ID."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO uploads (
                user_id, original_filename, stored_filename, file_size_kb,
                row_count, col_count, date_range, total_sales, quality_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                original_filename,
                stored_filename,
                round(file_size_kb, 1),
                row_count,
                col_count,
                date_range,
                round(total_sales, 2),
                quality_status,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_user_uploads(user_id: int, limit: int = 10) -> List[sqlite3.Row]:
    """Return the most recent dataset uploads belonging to a user."""
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM uploads
            WHERE user_id = ?
            ORDER BY uploaded_at DESC, id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return rows


def get_upload_by_id(upload_id: int, user_id: int) -> Optional[sqlite3.Row]:
    """Fetch a single upload record owned by the logged-in user."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM uploads WHERE id = ? AND user_id = ?",
            (upload_id, user_id),
        ).fetchone()
    return row