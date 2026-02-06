import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words("english"))

def preprocess(text):
    """
    Preprocess text: tokenize, remove stopwords and non-alpha, lowercase.
    Returns: cleaned string.
    """
    if not text or not isinstance(text, str):
        return ""  # Handle empty input
    
    try:
        tokens = word_tokenize(text.lower())
        tokens = [w for w in tokens if w.isalpha() and w not in stop_words]
        return " ".join(tokens)
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return ""