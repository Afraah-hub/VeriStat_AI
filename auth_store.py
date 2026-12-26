"""SQLite-backed user authentication (PBKDF2-SHA256) and per-user chat history store."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR

DB_PATH = DATA_DIR / "statpilot.db"
_PBKDF2_ITERS = 120_000
_SESSION_DAYS = 30
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).isoformat()


def _hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERS)
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        alg, iters_s, salt_hex, expected_hex = stored.split("$", 3)
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters_s))
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthHistoryStore:
    """Thread-safe SQLite store for user accounts, sessions, and chat conversations."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    dataset_id TEXT,
                    dataset_name TEXT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conv_user_updated
                    ON conversations (user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_msg_conv_created
                    ON messages (conversation_id, created_at ASC);
                """
            )

    # ---------- User Auth ----------

    def register_user(self, name: str, email: str, password: str) -> tuple[dict[str, Any], str]:
        clean_name = name.strip()
        clean_email = email.strip().lower()
        if len(clean_name) < 2:
            raise ValueError("Please enter your name (at least 2 characters).")
        if not _EMAIL_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters long.")

        user_id = f"usr-{uuid.uuid4().hex[:12]}"
        now = _iso()
        pw_hash = _hash_password(password)

        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, clean_name, clean_email, pw_hash, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("An account with this email already exists. Please sign in.") from exc

        token = self.create_session(user_id)
        return {"id": user_id, "name": clean_name, "email": clean_email, "created_at": now}, token

    def authenticate_user(self, email: str, password: str) -> tuple[dict[str, Any], str]:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Invalid email or password.")

        token = self.create_session(row["id"])
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }, token

    def create_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        now = _utc_now()
        exp = now + timedelta(days=_SESSION_DAYS)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (_hash_token(token), user_id, _iso(now), _iso(exp)),
            )
        return token

    def get_user_by_token(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        th = _hash_token(token)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.name, u.email, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (th,),
            ).fetchone()
            if not row:
                return None
            try:
                exp = datetime.fromisoformat(row["expires_at"])
                if exp < _utc_now():
                    conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
                    return None
            except Exception:
                return None
            return {
                "id": row["id"],
                "name": row["name"],
                "email": row["email"],
                "created_at": row["created_at"],
            }

    def revoke_session(self, token: str | None) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))

    # ---------- Chat History ----------

    def save_exchange(
        self,
        user_id: str,
        question: str,
        report_dict: dict[str, Any],
        dataset_id: str,
        dataset_name: str,
        conversation_id: str | None = None,
    ) -> str:
        """Append a user question and 7-part assistant report to a conversation (creating one if needed)."""
        now = _iso()
        title = question.strip()[:72] + ("…" if len(question.strip()) > 72 else "")

        with self._connect() as conn:
            conv_id = conversation_id
            if conv_id:
                existing = conn.execute(
                    "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                    (conv_id, user_id),
                ).fetchone()
                if not existing:
                    conv_id = None

            if not conv_id:
                conv_id = f"conv-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO conversations (id, user_id, dataset_id, dataset_name, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conv_id, user_id, dataset_id, dataset_name, title, now, now),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ?, dataset_id = ?, dataset_name = ? WHERE id = ? AND user_id = ?",
                    (now, dataset_id, dataset_name, conv_id, user_id),
                )

            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, report_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (f"msg-{uuid.uuid4().hex[:12]}", conv_id, "user", question, None, now),
            )
            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, report_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    f"msg-{uuid.uuid4().hex[:12]}",
                    conv_id,
                    "assistant",
                    report_dict.get("direct_answer", ""),
                    json.dumps(report_dict),
                    _iso(),
                ),
            )
        return conv_id

    def list_conversations(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.dataset_id, c.dataset_name, c.created_at, c.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user') AS message_count
                FROM conversations c
                WHERE c.user_id = ?
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, user_id: str, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conv = conn.execute(
                "SELECT id, title, dataset_id, dataset_name, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if not conv:
                return None
            msgs = conn.execute(
                "SELECT id, role, content, report_json, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()

        parsed_msgs: list[dict[str, Any]] = []
        for m in msgs:
            parsed_msgs.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "report": json.loads(m["report_json"]) if m["report_json"] else None,
                    "created_at": m["created_at"],
                }
            )
        result = dict(conv)
        result["messages"] = parsed_msgs
        return result

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0


# Singleton instance
auth_store = AuthHistoryStore()
