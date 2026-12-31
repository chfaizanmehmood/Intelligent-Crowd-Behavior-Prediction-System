"""One-time database setup. Run it yourself in PowerShell; passwords are typed there and never leave your computer.

What it does:
  1. asks for the password of the PostgreSQL administrator account ("postgres"), which you chose at install time;
  2. creates a limited database user "icbps_app" (random password) and an empty database "icbps";
  3. asks you to choose the password of the first Admin and the first Operator of the ICBPS web app;
  4. writes backend-pipeline/.env (database address and a secret for login tokens; never committed to Git);
  5. creates the tables and the two accounts.
It can be run again: existing database, user and accounts are kept.
"""
import getpass
import secrets
import sys
from pathlib import Path

import psycopg2
from psycopg2 import sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / "icbps-backend-m1-m2"))
from icbps_pipeline import db as dbm  # noqa: E402
from icbps_pipeline.auth import hash_password  # noqa: E402

ENV = Path(__file__).resolve().parents[1] / ".env"
HOST, PORT, NAME, APP_USER = "localhost", 5432, "icbps", "icbps_app"


def ask_new(label: str) -> str:
    while True:
        one = getpass.getpass(f"Choose the password for the {label} (at least 8 characters): ")
        if len(one) < 8:
            print("  too short"); continue
        if one != getpass.getpass("  type it again: "):
            print("  they differ"); continue
        return one


def main():
    app_password = None
    if ENV.exists() and dbm.database_url():
        print(".env already exists: keeping the existing database user.")
    else:
        admin_pw = getpass.getpass("PostgreSQL administrator (postgres) password: ")
        try:
            conn = psycopg2.connect(host=HOST, port=PORT, user="postgres", password=admin_pw, dbname="postgres")
        except psycopg2.OperationalError as err:
            sys.exit(f"Could not connect: {str(err).strip()}\nCheck the password, or ask for the reset steps.")
        conn.autocommit = True
        app_password = secrets.token_urlsafe(24)
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_USER,))
            if cur.fetchone():
                cur.execute(sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD %s").format(sql.Identifier(APP_USER)), (app_password,))
            else:
                cur.execute(sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD %s").format(sql.Identifier(APP_USER)), (app_password,))
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (NAME,))
            if not cur.fetchone():
                cur.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(NAME), sql.Identifier(APP_USER)))
        conn.close()
        ENV.write_text(f"ICBPS_DATABASE_URL=postgresql+psycopg2://{APP_USER}:{app_password}@{HOST}:{PORT}/{NAME}\n"
                       f"ICBPS_JWT_SECRET={secrets.token_urlsafe(48)}\n", encoding="utf-8")
        print("Database and .env created.")

    factory = dbm.make_session_factory(dbm.database_url())
    with factory() as db:
        for username, role, label in (("admin", "admin", "Admin account 'admin'"), ("operator", "operator", "Operator account 'operator'")):
            if db.query(dbm.User).filter_by(username=username).first():
                print(f"  account '{username}' exists, kept"); continue
            db.add(dbm.User(username=username, full_name=username.title(), role=role, password_hash=hash_password(ask_new(label))))
            db.commit(); print(f"  account '{username}' created")
    print("Done. Start the backend as usual and log in with these accounts.")


if __name__ == "__main__":
    main()
