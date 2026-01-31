# src/api/main.py
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
import joblib
from sqlalchemy.orm import Session
from src.database import SessionLocal, engine
from src.models import Feedback, Base
from src.preprocessing import preprocess_text
from src.categorization import get_issue_category, get_priority, get_recommended_action

# Create tables if not already (run once - safe to call multiple times)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Intelligent Feedback Analyzer",
    description="API to analyze customer feedback and save results",
    version="1.0.0"
)

# Load saved model & vectorizer (from Day 3)
MODEL_PATH = r"models/best_sentiment_model.pkl"  # adjust if name different
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Pydantic model for input validation
class FeedbackRequest(BaseModel):
    feedback_text: str

# Pydantic model for response (clean output)
class FeedbackResponse(BaseModel):
    sentiment: str
    confidence: float
    issue_category: str
    priority: str
    recommended_action: str

# Dependency to get DB session (opens & closes automatically)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/feedback/analyze", response_model=FeedbackResponse)
def analyze_feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    """
    Main endpoint: Analyze feedback text and save result to DB
    """
    try:
        # Step 1: Preprocess text (Day 2)
        cleaned = preprocess_text(request.feedback_text)
        if not cleaned.strip():
            raise HTTPException(status_code=400, detail="Empty or invalid feedback text")

        # Step 2: Predict sentiment (Day 3 model)
        features = vectorizer.transform([cleaned])
        sentiment = model.predict(features)[0]
        confidence = float(model.predict_proba(features).max())  # highest probability

        # Step 3: Get category, priority, action (Day 4)
        category = get_issue_category(cleaned)
        priority = get_priority(sentiment, category)
        action = get_recommended_action(priority)

        # Step 4: Save to MySQL (Day 1 setup)
        db_feedback = Feedback(
            customer_id=0,  # placeholder - make dynamic later
            feedback_text=request.feedback_text,
            feedback_source="API",
            cleaned_text=cleaned,
            sentiment=sentiment,
            confidence=confidence,
            issue_category=category,
            priority=priority,
            recommended_action=action
        )
        db.add(db_feedback)
        db.commit()
        db.refresh(db_feedback)  # get auto-generated ID

        # Step 5: Return clean JSON
        return FeedbackResponse(
            sentiment=sentiment,
            confidence=round(confidence, 2),
            issue_category=category,
            priority=priority,
            recommended_action=action
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")