import joblib
from src.preprocessing import preprocess_text

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/best_sentiment_model.pkl")  # adjust name if different

text = "Payment deducted but course still locked"
cleaned = preprocess_text(text)  # use your function
features = vectorizer.transform([cleaned])
test_vec = vectorizer.transform(["App crashes every time I open it"])
top_features = sorted(zip(vectorizer.get_feature_names_out(), test_vec.toarray()[0]), key=lambda x: x[1], reverse=True)[:10]
print("Top TF-IDF features in test text:", top_features)
pred = model.predict(features)[0]
prob = model.predict_proba(features)[0]
conf = max(prob)
class_prob = dict(zip(model.classes_, prob))

print("Cleaned text:", cleaned)
print("Prediction:", pred)
print("Confidence:", round(conf, 2))
print("Class probabilities:", class_prob)