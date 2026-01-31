# Intelligent Customer Feedback Analysis & Decision Support System

**Company**: InsightLoop Analytics Pvt. Ltd.  
**Project Goal**: Build an ML + NLP-powered system to automatically analyze unstructured customer feedback (reviews, tickets, surveys), detect sentiment, classify issues, assign priority, and expose results via REST APIs for fast business action.

## Setup
- Python 3.10+
- NLP/ML: NLTK (tokenization, lemmatization, POS), scikit-learn (TF-IDF + models)
- Data: pandas
- Database: MySQL + SQLAlchemy (for storing analyzed results)
- API (Day 5+): FastAPI + Uvicorn
- Testing (Day 6): Postman
1. `python -m venv venv`
2. `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. Download NLTK data (run once):
   ```python
   import nltk
   nltk.download(['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger'])'''
5. Database: MySQL + SQLAlchemy (for storing analyzed results)
  a. Install MySQL (XAMPP / MySQL Community Server)
  b. Create database:SQLCREATE DATABASE feedback_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;c. Update connection string in src/database.py (change password):PythonDATABASE_URL = "mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/feedback_db"d. Create the feedback table (run once):Create temp script scripts/create_tables.py:Pythonfrom src.database import engine
  from src.models import Base

  Base.metadata.create_all(bind=engine)
  print("Table 'feedback' created successfully!")Run:PowerShellpython scripts/create_tables.pye. Verify in MySQL (Workbench / terminal):SQLUSE feedback_db;
  SHOW TABLES;          -- should show 'feedback'
  DESCRIBE feedback;    -- see all columns

## Project Status (as of Day 2 – January 28, 2026)
🚀 Next: Day 3 – Feature Engineering & Model Training

### Completed Milestones

**Day 1 – Problem Understanding & Data Preparation**
- Defined full problem scope: sentiment detection + issue categorization + priority scoring
- Created clean project structure (src/, data/, models/, scripts/, notebooks/)
- Fixed & loaded Kaggle dataset (`data/raw/customer_feedback_kaggle.csv`)
  - 96 feedback samples
  - Columns: Text, Sentiment (Positive/Negative), Source, etc.
  - Sentiment balance: ~55% Positive, ~45% Negative
- Explored data (text lengths, sources, noise)
- Defined API contract:
  - **Input**: `{"feedback_text": "string"}`
  - **Output**: `{"sentiment": "POSITIVE/NEGATIVE", "confidence": 0.XX, "issue_category": "...", "priority": "HIGH/MEDIUM/LOW", "recommended_action": "..."}`

**Day 2 – NLP Text Preprocessing Pipeline**
- Built robust preprocessing in `src/preprocessing.py`:
  - Lowercasing + punctuation removal
  - Contraction expansion ("can't" → "cannot", "I'm" → "i am")
  - Negation handling ("not good" → "not_good")
  - POS-aware lemmatization ("listening" → "listen", adjectives kept intact)
  - Custom stopwords (kept "not", "very", "so" for better sentiment)
- Processed full dataset → saved as `data/processed/cleaned_feedback.csv`
- Verified output: space-separated tokens, verbs correctly lemmatized, negations preserved

**Day 3 – Feature Engineering & Model Training** (Completed)
- Applied TF-IDF vectorization (uni/bi-gram, max_features=5000)
- Split data (75/25, stratified)
- Trained & evaluated 3 models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Selected best model (Logistic)
- Saved vectorizer & best model to `models/`

**Day 4 – Issue Categorization & Priority Logic**  
- Created `src/categorization.py`  
- Keyword-based category detection (PAYMENT, ACCESS, TECHNICAL, etc.)  
- Priority rules (Negative + Payment/Access = HIGH)  
- Action recommendations (Immediate / 24h / Monitor)

**Day 5 – REST API Development (FastAPI)**  
- Built `src/api/main.py`  
- Created POST `/feedback/analyze` endpoint  
- Integrated full pipeline: preprocess → predict → categorize → prioritize → **save to MySQL** → return JSON  
- Added Pydantic validation & error handling  
- Local API running at http://127.0.0.1:8000/docs (Swagger UI)
- 
**Postman Collection**  
All API endpoints tested and exported: [postman_collection.json](C:\Users\amand\Desktop\feedback_analysis_system\postman_collection.json)

**Day 6 – API Testing, Validation & Documentation**  
- Thorough testing in Postman & Swagger (10+ cases: valid, invalid, empty, long, emojis)  
- Verified sentiment, category, priority, action correct  
- Confirmed MySQL storage  
- Final code cleanup (no debug prints, formatted)  
- Updated README  
- Exported Postman collection  

- Production-ready local project delivered
