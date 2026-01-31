# src/database.py
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# 1. Connection string (DATABASE_URL)
DATABASE_URL = "mysql+pymysql://root:1234@localhost:3306/feedback_db"


engine = create_engine(
    DATABASE_URL,
    echo=False,                    # set to True if you want to see all SQL queries in console (good for debugging)
    pool_pre_ping=True             # checks if connection is alive before using (prevents stale connections)
)

# 2. Session factory
SessionLocal = sessionmaker(
    autocommit=False,              # we will manually commit (safer)
    autoflush=False,               # don't auto-save changes
    bind=engine                    # connect this session factory to our engine
)


# 3. Base class for all models (tables)
Base = declarative_base()


# 4. Dependency for FastAPI (used later in Day 5)
def get_db():
    db = SessionLocal()            # create a new session
    try:
        yield db                   # give the session to the API endpoint
    finally:
        db.close()                 # always close when done (important!)