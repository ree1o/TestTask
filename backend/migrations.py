"""Small additive SQLite migrations for the local project database."""
from sqlalchemy import inspect
from sqlalchemy.engine import Engine


def upgrade(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        raise RuntimeError("Only SQLite schema migration is configured")
    columns = {column["name"] for column in inspect(engine).get_columns("claims")}
    if "person" not in columns:
        with engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE claims ADD COLUMN person TEXT")
