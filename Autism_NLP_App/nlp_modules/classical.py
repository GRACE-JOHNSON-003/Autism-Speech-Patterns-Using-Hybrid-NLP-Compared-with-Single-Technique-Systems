def classical_nlp(text):
    """
    Rule-based classification for autism emotions.
    Returns: sad, happy, angry, neutral, or unknown.
    """
    if not text or not isinstance(text, str):
        return "unknown"  # Handle empty or invalid input
    
    text = text.lower().strip()
    
    # Expanded Sad List (added synonyms for autism contexts like anxiety)
    if any(word in text for word in 
           ["sad", "tired", "lonely", "hate", "hates", "nobody", "scared", "afraid", "worried", "upset", "crying", "beaten", "anxious", "stressed"]):
        return "sad"
    
    # Expanded Happy List
    if any(word in text for word in 
           ["happy", "excited", "calm", "good", "great", "joy", "smile", "fun", "laugh", "playful"]):
        return "happy"
    
    # Expanded Angry List
    if any(word in text for word in 
           ["angry", "no", "stop", "noise", "mad", "irritated", "frustrated", "yell", "furious", "rage"]):
        return "angry"
    
    # Neutral List for greetings/common phrases
    if any(word in text for word in 
           ["hi", "hello", "how are you", "fine", "okay", "thanks", "bye"]):
        return "neutral"
    
    return "unknown"