from sqlalchemy import text
from db import get_engine

engine = get_engine()
with engine.connect() as conn:
    db_name = conn.execute(text("SELECT DATABASE()")).scalar()
    tables = [row[0] for row in conn.execute(text("SHOW TABLES"))]

print("Connected to database:", db_name)
print("Tables found:", tables)