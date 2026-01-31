# src/models.py
from sqlalchemy import Column, Integer, String, Float, Text, DateTime
from sqlalchemy.sql import func
from src.database import Base   # import Base from database.py

class Feedback(Base):
    __tablename__ = "feedback"   # table name in MySQL

    feedback_id = Column(Integer, primary_key=True, autoincrement=True)
    # Primary key, auto-increment (1,2,3...)

    customer_id = Column(Integer, nullable=False)
    # Who sent feedback (can be 0 for now, later link to real customer)

    feedback_text = Column(Text, nullable=False)
    # Raw original message (can be long)

    feedback_source = Column(String(50), nullable=False)
    # "API", "Twitter", "Yelp", etc.

    created_date = Column(DateTime, server_default=func.now(), nullable=False)
    # Auto-set to current time when row is created

    # Fields filled after analysis (Day 5 API)
    cleaned_text = Column(Text, nullable=True)
    sentiment = Column(String(20), nullable=True)          # "POSITIVE" / "NEGATIVE"
    confidence = Column(Float, nullable=True)              # 0.0 to 1.0
    issue_category = Column(String(50), nullable=True)     # "PAYMENT", "TECHNICAL", etc.
    priority = Column(String(20), nullable=True)           # "HIGH", "MEDIUM", "LOW"
    recommended_action = Column(String(100), nullable=True)