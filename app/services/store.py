"""Short-lived connections and parameterized queries for the local MySQL instance."""

import hashlib
import json
import secrets
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mysql.connector
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from mysql.connector import IntegrityError

from app.accounts import Login, Profile, Registration, Session
from app.schemas import HistoryEntry, Prediction


class DuplicateAccount(Exception):
    pass


def digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class Store:
    def __init__(self, config: Path):
        self.options = json.loads(config.read_text())
        self.hasher = PasswordHasher()
        self.dummy = self.hasher.hash(secrets.token_urlsafe(32))
        with self.cursor() as cursor:
            cursor.execute("SELECT id FROM users LIMIT 0")
            cursor.fetchall()

    @contextmanager
    def cursor(self):
        with mysql.connector.connect(
            **self.options, time_zone="+00:00", connection_timeout=5
        ) as db:
            with db.cursor(dictionary=True) as cursor:
                yield cursor
                db.commit()

    def register(self, data: Registration) -> Session:
        encoded = self.hasher.hash(data.password.get_secret_value())
        with self.cursor() as cur:
            try:
                cur.execute(
                    "INSERT INTO users (username,gmail,full_name,phone,password_hash) VALUES (%s,%s,%s,%s,%s)",
                    (data.username, data.gmail, data.full_name, data.phone, encoded),
                )
            except IntegrityError as exc:
                if exc.errno == 1062:
                    raise DuplicateAccount from exc
                raise
            profile = Profile(id=cur.lastrowid, **data.model_dump(exclude={"password"}))
            return self._issue(cur, profile)

    def login(self, data: Login) -> Session | None:
        key = data.identifier.strip()
        with self.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE username=%s OR gmail=%s", (key, key))
            row = cur.fetchone()
            try:
                self.hasher.verify(
                    row["password_hash"] if row else self.dummy, data.password.get_secret_value()
                )
            except VerifyMismatchError:
                return None
            return self._issue(cur, Profile.model_validate(row)) if row else None

    @staticmethod
    def _issue(cur, profile: Profile) -> Session:
        token = secrets.token_urlsafe(32)
        expiry = datetime.now(UTC) + timedelta(hours=12)
        cur.execute("DELETE FROM sessions WHERE expires_at <= UTC_TIMESTAMP(6)")
        cur.execute(
            "INSERT INTO sessions (digest,user_id,expires_at) VALUES (%s,%s,%s)",
            (digest(token), profile.id, expiry.replace(tzinfo=None)),
        )
        return Session(access_token=token, user=profile, expires_at=expiry)

    def owner(self, token: str) -> int | None:
        with self.cursor() as cur:
            cur.execute(
                "SELECT user_id FROM sessions WHERE digest=%s AND expires_at>UTC_TIMESTAMP(6)",
                (digest(token),),
            )
            row = cur.fetchone()
            return row["user_id"] if row else None

    def logout(self, token: str):
        with self.cursor() as cur:
            cur.execute("DELETE FROM sessions WHERE digest=%s", (digest(token),))

    def save(self, user_id: int, result: Prediction):
        with self.cursor() as cur:
            cur.execute(
                "INSERT INTO history (user_id,requested_crop,detected_crop,classified_crop,condition_label,confidence,result) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (
                    user_id,
                    result.crop.value if result.crop_source == "user" else None,
                    result.crop_scores[0].label,
                    result.crop.value,
                    result.prediction.label,
                    result.prediction.confidence,
                    result.model_dump_json(),
                ),
            )

    def history(self, user_id: int, before: int | None, limit: int) -> list[HistoryEntry]:
        with self.cursor() as cur:
            cur.execute(
                "SELECT id,created_at,result FROM history WHERE user_id=%s "
                "AND (%s IS NULL OR id<%s) ORDER BY id DESC LIMIT %s",
                (user_id, before, before, limit),
            )
            return [
                HistoryEntry(
                    id=row["id"],
                    created_at=row["created_at"].replace(tzinfo=UTC),
                    result=Prediction.model_validate_json(row["result"]),
                )
                for row in cur.fetchall()
            ]
