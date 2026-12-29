from sqlalchemy import create_engine, inspect

from backend.migrations import upgrade


def test_additive_claim_person_migration(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/old.db")
    with engine.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE claims (id INTEGER PRIMARY KEY, kind TEXT)")
    upgrade(engine)
    assert "person" in {column["name"] for column in inspect(engine).get_columns("claims")}
    assert "surface" in {column["name"] for column in inspect(engine).get_columns("claims")}
    engine.dispose()
