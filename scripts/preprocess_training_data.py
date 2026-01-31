import pandas as pd
from src.preprocessing import preprocess_text

INPUT_PATH=r"C:\Users\amand\Desktop\feedback_analysis_system\data\raw\customer_feedback_kaggle.csv"
OUTPUT_PATH=r"data/processed/cleaned_feedback.csv"

print("Loading dataset...")
df=pd.read_csv(INPUT_PATH)

print("Preprocessing text...")
df['cleaned_text']=df['Text'].apply(preprocess_text)
#drop rows with empty cleaned text(if any)
df=df[df['cleaned_text'].str.strip() !='']

#save
df.to_csv(OUTPUT_PATH)
print(f"Saved to {OUTPUT_PATH}")
print("\nShape after cleaning:", df.shape)
print("Sample cleaned:")
print(df[['Text', 'cleaned_text', 'Sentiment']].head(8))
print("\nCleaned text length stats:")
print(df['cleaned_text'].str.len().describe())