"""SQLite persistence layer for users, saved portfolios, holdings, preferences, and simulation runs.

Uses secure PBKDF2-HMAC-SHA256 password hashing with random per-user salts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

import config


def _get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Create all database tables if they do not exist."""
    conn = _get_conn(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT DEFAULT '',
                email TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_preferences (
                user_key TEXT PRIMARY KEY,
                theme TEXT DEFAULT 'dark',
                risk_free_rate REAL DEFAULT 0.068,
                inflation_rate REAL DEFAULT 0.055,
                default_capital REAL DEFAULT 500000.0,
                default_sip REAL DEFAULT 15000.0,
                brokerage_bps REAL DEFAULT 0.0,
                statutory_cost_bps REAL DEFAULT 12.0,
                slippage_bps REAL DEFAULT 5.0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_key TEXT NOT NULL DEFAULT 'guest',
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                strategy TEXT NOT NULL,
                risk_profile TEXT DEFAULT 'Moderate',
                initial_capital REAL NOT NULL,
                monthly_sip REAL DEFAULT 0.0,
                horizon_years INTEGER DEFAULT 5,
                expected_return REAL,
                expected_volatility REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                health_score REAL,
                constraints_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolio_holdings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                portfolio_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                company_name TEXT DEFAULT '',
                sector TEXT DEFAULT '',
                weight REAL NOT NULL,
                allocated_amount REAL DEFAULT 0.0,
                latest_price REAL DEFAULT 0.0,
                whole_shares INTEGER DEFAULT 0,
                est_annual_return REAL DEFAULT 0.0,
                individual_vol REAL DEFAULT 0.0,
                risk_contribution_pct REAL DEFAULT 0.0,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_key TEXT NOT NULL DEFAULT 'guest',
                portfolio_id INTEGER,
                sim_type TEXT NOT NULL,
                name TEXT NOT NULL,
                params_json TEXT DEFAULT '{}',
                summary_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS analytical_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                portfolio_id INTEGER NOT NULL,
                metric_group TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(id) ON DELETE CASCADE
            );
            """
        )
        # Safe additive migration for pre-existing DB files
        existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "full_name" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN full_name TEXT DEFAULT ''")
        if "email" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT DEFAULT ''")
        conn.commit()
    finally:
        conn.close()


# ---------------- Authentication (PBKDF2-HMAC-SHA256) ----------------

def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex()


def register_user(
    username: str,
    password: str,
    full_name: str = "",
    email: str = "",
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    uname = username.strip().lower()
    fname = full_name.strip()
    em = email.strip().lower()
    if len(uname) < 3:
        return False, "Username must be at least 3 characters."
    if not uname.replace("_", "").replace(".", "").replace("-", "").isalnum():
        return False, "Username can only contain letters, numbers, '.', '-', or '_'."
    if em and ("@" not in em or "." not in em.split("@")[-1]):
        return False, "Please enter a valid email address (or leave it blank)."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn(db_path)
    try:
        conn.execute(
            """
            INSERT INTO users (username, full_name, email, password_hash, salt, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (uname, fname, em, pw_hash, salt, now),
        )
        conn.commit()
        return True, f"Account '{uname}' created successfully. You can now sign in."
    except sqlite3.IntegrityError:
        return False, f"Username '{uname}' is already registered."
    finally:
        conn.close()


def authenticate_user(username: str, password: str, db_path: Optional[Path] = None) -> Tuple[bool, str]:
    uname = username.strip().lower()
    if not uname or not password:
        return False, "Please enter both username and password."
    conn = _get_conn(db_path)
    try:
        row = conn.execute("SELECT password_hash, salt FROM users WHERE username = ?", (uname,)).fetchone()
        if not row:
            return False, "Invalid username or password."
        check = _hash_password(password, row["salt"])
        if hmac.compare_digest(check, row["password_hash"]):
            return True, uname
        return False, "Invalid username or password."
    finally:
        conn.close()


def get_user_profile(username: str, db_path: Optional[Path] = None) -> Optional[Dict]:
    uname = username.strip().lower()
    conn = _get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT id, username, full_name, email, created_at FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def change_password(
    username: str,
    old_password: str,
    new_password: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    ok, _ = authenticate_user(username, old_password, db_path=db_path)
    if not ok:
        return False, "Current password is incorrect."
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters."
    if old_password == new_password:
        return False, "New password must be different from current password."
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(new_password, salt)
    conn = _get_conn(db_path)
    try:
        conn.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE username = ?",
            (pw_hash, salt, username.strip().lower()),
        )
        conn.commit()
        return True, "Password updated successfully."
    finally:
        conn.close()


# ---------------- Preferences ----------------

def save_preferences(user_key: str, prefs: Dict, db_path: Optional[Path] = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn(db_path)
    try:
        conn.execute(
            """
            INSERT INTO user_preferences (
                user_key, theme, risk_free_rate, inflation_rate, default_capital,
                default_sip, brokerage_bps, statutory_cost_bps, slippage_bps, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_key) DO UPDATE SET
                theme=excluded.theme,
                risk_free_rate=excluded.risk_free_rate,
                inflation_rate=excluded.inflation_rate,
                default_capital=excluded.default_capital,
                default_sip=excluded.default_sip,
                brokerage_bps=excluded.brokerage_bps,
                statutory_cost_bps=excluded.statutory_cost_bps,
                slippage_bps=excluded.slippage_bps,
                updated_at=excluded.updated_at
            """,
            (
                user_key,
                prefs.get("theme", "dark"),
                float(prefs.get("risk_free_rate", config.DEFAULT_RISK_FREE_RATE)),
                float(prefs.get("inflation_rate", config.DEFAULT_INFLATION_RATE)),
                float(prefs.get("default_capital", 500000.0)),
                float(prefs.get("default_sip", 15000.0)),
                float(prefs.get("brokerage_bps", config.DEFAULT_BROKERAGE_BPS)),
                float(prefs.get("statutory_cost_bps", config.DEFAULT_STATUTORY_COST_BPS)),
                float(prefs.get("slippage_bps", config.DEFAULT_SLIPPAGE_BPS)),
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_preferences(user_key: str, db_path: Optional[Path] = None) -> Dict:
    conn = _get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM user_preferences WHERE user_key = ?", (user_key,)).fetchone()
        if row:
            return dict(row)
        return {
            "user_key": user_key,
            "theme": "dark",
            "risk_free_rate": config.DEFAULT_RISK_FREE_RATE,
            "inflation_rate": config.DEFAULT_INFLATION_RATE,
            "default_capital": 500000.0,
            "default_sip": 15000.0,
            "brokerage_bps": config.DEFAULT_BROKERAGE_BPS,
            "statutory_cost_bps": config.DEFAULT_STATUTORY_COST_BPS,
            "slippage_bps": config.DEFAULT_SLIPPAGE_BPS,
        }
    finally:
        conn.close()


# ---------------- Portfolios CRUD ----------------

def save_portfolio(
    user_key: str,
    name: str,
    strategy: str,
    initial_capital: float,
    holdings_df: pd.DataFrame,
    description: str = "",
    risk_profile: str = "Moderate",
    monthly_sip: float = 0.0,
    horizon_years: int = 5,
    expected_return: Optional[float] = None,
    expected_volatility: Optional[float] = None,
    sharpe_ratio: Optional[float] = None,
    max_drawdown: Optional[float] = None,
    health_score: Optional[float] = None,
    constraints_dict: Optional[Dict] = None,
    analytical_snapshot: Optional[Dict] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Persist a portfolio and all its holdings atomically. Returns portfolio_id."""
    if not name or not name.strip():
        raise ValueError("Portfolio name cannot be empty.")
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO portfolios (
                user_key, name, description, strategy, risk_profile, initial_capital,
                monthly_sip, horizon_years, expected_return, expected_volatility,
                sharpe_ratio, max_drawdown, health_score, constraints_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_key, name.strip(), description.strip(), strategy, risk_profile,
                float(initial_capital), float(monthly_sip), int(horizon_years),
                expected_return, expected_volatility, sharpe_ratio, max_drawdown,
                health_score, json.dumps(constraints_dict or {}), now, now,
            ),
        )
        portfolio_id = int(cur.lastrowid)

        if holdings_df is not None and not holdings_df.empty:
            rows = []
            for r in holdings_df.to_dict(orient="records"):
                rows.append((
                    portfolio_id,
                    str(r.get("Symbol", "")),
                    str(r.get("Company", "")),
                    str(r.get("Sector", "")),
                    float(r.get("Weight", 0.0)),
                    float(r.get("Allocated_Amount", 0.0)),
                    float(r.get("Latest_Price", 0.0)),
                    int(r.get("Whole_Shares", 0)),
                    float(r.get("Est_Annual_Return", 0.0)),
                    float(r.get("Individual_Vol", 0.0)),
                    float(r.get("Risk_Contribution_Pct", 0.0)),
                ))
            conn.executemany(
                """
                INSERT INTO portfolio_holdings (
                    portfolio_id, symbol, company_name, sector, weight, allocated_amount,
                    latest_price, whole_shares, est_annual_return, individual_vol, risk_contribution_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        if analytical_snapshot:
            conn.execute(
                "INSERT INTO analytical_results (portfolio_id, metric_group, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (portfolio_id, "summary_snapshot", json.dumps(analytical_snapshot, default=str), now),
            )

        conn.commit()
        return portfolio_id
    finally:
        conn.close()


def list_portfolios(user_key: Optional[str] = None, db_path: Optional[Path] = None) -> pd.DataFrame:
    conn = _get_conn(db_path)
    try:
        if user_key:
            df = pd.read_sql_query(
                "SELECT * FROM portfolios WHERE user_key = ? ORDER BY updated_at DESC",
                conn, params=(user_key,),
            )
        else:
            df = pd.read_sql_query("SELECT * FROM portfolios ORDER BY updated_at DESC", conn)
        return df
    finally:
        conn.close()


def get_portfolio(portfolio_id: int, db_path: Optional[Path] = None) -> Tuple[Optional[Dict], pd.DataFrame]:
    conn = _get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM portfolios WHERE id = ?", (int(portfolio_id),)).fetchone()
        if not row:
            return None, pd.DataFrame()
        holdings = pd.read_sql_query(
            "SELECT * FROM portfolio_holdings WHERE portfolio_id = ? ORDER BY weight DESC",
            conn, params=(int(portfolio_id),),
        )
        return dict(row), holdings
    finally:
        conn.close()


def update_portfolio_meta(
    portfolio_id: int,
    name: str,
    description: str,
    monthly_sip: float,
    horizon_years: int,
    db_path: Optional[Path] = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn(db_path)
    try:
        conn.execute(
            """
            UPDATE portfolios
            SET name=?, description=?, monthly_sip=?, horizon_years=?, updated_at=?
            WHERE id=?
            """,
            (name.strip(), description.strip(), float(monthly_sip), int(horizon_years), now, int(portfolio_id)),
        )
        conn.commit()
    finally:
        conn.close()


def delete_portfolio(portfolio_id: int, db_path: Optional[Path] = None) -> None:
    conn = _get_conn(db_path)
    try:
        conn.execute("DELETE FROM portfolios WHERE id = ?", (int(portfolio_id),))
        conn.commit()
    finally:
        conn.close()


# ---------------- Simulation Runs ----------------

def log_simulation(
    user_key: str,
    sim_type: str,
    name: str,
    params: Dict,
    summary: Dict,
    portfolio_id: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO simulation_runs (user_key, portfolio_id, sim_type, name, params_json, summary_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_key, portfolio_id, sim_type, name, json.dumps(params, default=str), json.dumps(summary, default=str), now),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def list_simulations(user_key: Optional[str] = None, limit: int = 50, db_path: Optional[Path] = None) -> pd.DataFrame:
    conn = _get_conn(db_path)
    try:
        if user_key:
            return pd.read_sql_query(
                "SELECT * FROM simulation_runs WHERE user_key = ? ORDER BY created_at DESC LIMIT ?",
                conn, params=(user_key, int(limit)),
            )
        return pd.read_sql_query(
            "SELECT * FROM simulation_runs ORDER BY created_at DESC LIMIT ?",
            conn, params=(int(limit),),
        )
    finally:
        conn.close()
