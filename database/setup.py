"""Provision a local MySQL schema. The administrator password is never persisted."""

import argparse
import getpass
import json
import os
import secrets
from pathlib import Path

import mysql.connector


def provision(path: Path, socket: str, admin: str) -> None:
    if path.exists():
        raise SystemExit("A credentials file already exists. Keep it for future launches.")
    options = {"unix_socket": socket} if socket else {"host": "127.0.0.1"}
    password = getpass.getpass(f"MySQL password for {admin}: ")
    with (
        mysql.connector.connect(user=admin, password=password, **options) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "CREATE DATABASE IF NOT EXISTS leaflens CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci"
        )
        cur.execute("USE leaflens")
        for statement in Path(__file__).with_name("schema.sql").read_text().split(";"):
            if statement.strip():
                cur.execute(statement)
        secret = secrets.token_urlsafe(36) + "!7aZ"
        cur.execute("CREATE USER 'leaflens_app'@'localhost' IDENTIFIED BY %s", (secret,))
        config = dict(options, user="leaflens_app", password=secret, database="leaflens")
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            json.dump(config, out)
        cur.execute("GRANT SELECT, INSERT ON leaflens.users TO 'leaflens_app'@'localhost'")
        cur.execute("GRANT SELECT, INSERT ON leaflens.history TO 'leaflens_app'@'localhost'")
        cur.execute(
            "GRANT SELECT, INSERT, DELETE ON leaflens.sessions TO 'leaflens_app'@'localhost'"
        )
    with mysql.connector.connect(**config) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM users")
        cur.fetchone()
    print("Leaflens database is ready. Keep the local credentials file private.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--admin", default="root")
    parser.add_argument(
        "--socket", default="/tmp/mysql.sock" if Path("/tmp/mysql.sock").exists() else ""
    )
    parser.add_argument("--config", type=Path, default=Path(".leaflens.mysql.json"))
    args = parser.parse_args()
    provision(args.config, args.socket, args.admin)
