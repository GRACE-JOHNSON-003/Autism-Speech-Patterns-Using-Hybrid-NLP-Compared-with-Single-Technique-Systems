from nlp_modules.classical import classical_nlp
from models.statistical_model import statistical_nlp

def hybrid_nlp(text):
    """
    Hybrid classification: Use rules first, then ML if unknown.
    Returns: sad, happy, angry, neutral, or unknown.
    """
    try:
        rule_result = classical_nlp(text)
        if rule_result != "unknown":
            return rule_result
        return statistical_nlp(text)
    except Exception as e:
        print(f"Error in hybrid prediction: {e}")
        return "unknown"