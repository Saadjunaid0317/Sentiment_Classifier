# utils.py
# This file contains helper functions for cleaning and preparing text
# Think of these as "tools" that the main model uses

import re                          # re = Regular Expressions, used to find/remove patterns in text
import string                      # string library gives us punctuation characters
import nltk                        # Natural Language Toolkit - NLP library

from nltk.corpus import stopwords  # Common words like "the", "is", "a" that don't carry meaning
from nltk.stem import WordNetLemmatizer  # Converts words to base form: "running" -> "run"

# Create a lemmatizer object (we'll use this to reduce words to their root form)
lemmatizer = WordNetLemmatizer()

# Get the list of English stopwords
# Example stopwords: "the", "is", "in", "a", "and", "to", "of"
stop_words = set(stopwords.words('english'))

# But wait! For sentiment analysis, words like "not", "no", "never" are VERY important
# If we remove them, "not good" becomes just "good" which is WRONG
# So we keep these negative words by removing them from the stopwords list
negative_words = {"no", "not", "never", "nor", "neither", "nothing", "nobody",
                  "nowhere", "hardly", "barely", "scarcely", "but", "however"}
stop_words = stop_words - negative_words  # Remove negative words from the stop list


def clean_text(text):
    """
    This function takes a raw sentence and cleans it up for the model.
    
    Example:
        Input:  "I LOVE the Design!! But hate the Performance :("
        Output: "love design hate performance"
    
    Steps:
    1. Lowercase everything
    2. Remove punctuation
    3. Remove stopwords
    4. Lemmatize (reduce to base word)
    """
    
    # Step 1: Convert to lowercase
    # "AMAZING" and "amazing" should be treated the same
    text = text.lower()
    
    # Step 2: Remove punctuation (! ? . , etc.)
    # We use a translation table that replaces each punctuation with nothing
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 3: Remove extra numbers and whitespace
    text = re.sub(r'\d+', '', text)  # Remove numbers like "123"
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    
    # Step 4: Split into individual words (this is called "tokenization")
    # "i love this" becomes ["i", "love", "this"]
    words = text.split()
    
    # Step 5: Remove stopwords AND lemmatize at the same time
    # We use a "list comprehension" - it's a compact for-loop
    # For each word: if it's NOT a stopword, lemmatize it and keep it
    cleaned_words = [
        lemmatizer.lemmatize(word)  # e.g., "running" -> "run", "features" -> "feature"
        for word in words
        if word not in stop_words  # e.g., skip "the", "is", "a"
    ]
    
    # Step 6: Join words back into a single string
    # ["love", "design", "hate", "performance"] -> "love design hate performance"
    return ' '.join(cleaned_words)


def clean_batch(texts):
    """
    Clean multiple sentences at once.
    Just applies clean_text() to each sentence in a list.
    
    Example:
        Input:  ["I love this!", "This is terrible"]
        Output: ["love", "terrible"]
    """
    return [clean_text(text) for text in texts]
