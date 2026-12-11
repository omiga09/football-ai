import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

load_dotenv()   # reads the .env file


def get_engine():
    """Create a connection to MySQL using the settings in .env."""
    url = URL.create(
        "mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 3306)),
        database=os.getenv("DB_NAME"),
    )
    return create_engine(url, pool_pre_ping=True)