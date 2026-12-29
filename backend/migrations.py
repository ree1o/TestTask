"""Small additive SQLite migrations for the local project database."""
from sqlalchemy import inspect
from sqlalchemy.engine import Engine


def upgrade(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        raise RuntimeError("Only SQLite schema migration is configured")
    columns = {column["name"] for column in inspect(engine).get_columns("claims")}
    missing = [column for column in ("person", "surface") if column not in columns]
    if missing:
        with engine.begin() as connection:
            for column in missing:
                connection.exec_driver_sql(f"ALTER TABLE claims ADD COLUMN {column} TEXT")
