import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from nlp_modules.preprocess import preprocess

print("STATISTICAL MODEL LOADED")  # Debug: Confirms loading

try:
    # Load dataset with error handling
    df = pd.read_csv("data/autism_data_500.csv")
    if df.empty:
        raise ValueError("Dataset is empty. Check 'data/autism_data_500.csv'.")
    
    # Preprocess text
    df["clean"] = df["text"].apply(lambda x: preprocess(str(x)) if x else "")
    
    # Train model
    vectorizer = TfidfVectorizer(max_features=1000)  # Limit features for efficiency
    X = vectorizer.fit_transform(df["clean"])
    y = df["label"]
    
    model = MultinomialNB()
    model.fit(X, y)
    
    print(f"Model trained on {len(df)} samples.")  # Debug: Training confirmation
    
except FileNotFoundError:
    print("Error: 'data/autism_data_500.csv' not found.")
    model = None
    vectorizer = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

# Prediction function with error handling
def statistical_nlp(text):
    """
    Predict emotion using statistical ML model.
    Returns: sad, happy, angry, neutral, or unknown.
    """
    if model is None or vectorizer is None:
        return "unknown"  # Fallback if model failed to load
    
    try:
        clean = preprocess(str(text))
        vec = vectorizer.transform([clean])
        prediction = model.predict(vec)[0]
        return prediction
    except Exception as e:
        print(f"Error in prediction: {e}")
        return "unknown"