# predict.py
# This is the interactive system — run this to predict sentiments
# It loads the already-trained model (no retraining needed)

import joblib        # To load our saved model files
import pandas as pd  # For saving results to CSV
import os            # For checking if files exist

from utils import clean_text, clean_batch


# ─────────────────────────────────────────────
# LOAD THE SAVED MODEL
# ─────────────────────────────────────────────

def load_model():
    """Load the trained model and vectorizer from saved files."""
    
    # Check if model files exist — if not, tell user to train first
    if not os.path.exists('model.pkl') or not os.path.exists('vectorizer.pkl'):
        print("❌ ERROR: Model files not found!")
        print("   Please run 'python model.py' first to train the model.")
        exit()
    
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer


# ─────────────────────────────────────────────
# PREDICTION FUNCTIONS
# ─────────────────────────────────────────────

def predict_single(text, model, vectorizer):
    """
    Predict the sentiment of a single sentence.
    
    How it works:
    1. Clean the text (lowercase, remove stopwords, etc.)
    2. Convert to numbers using the vectorizer
    3. Model predicts the class
    4. Model also gives probability for each class
    
    Returns: (predicted_label, probabilities_dict)
    """
    
    # Step 1: Clean the text the same way we cleaned training data
    cleaned = clean_text(text)
    
    # Step 2: Convert to numbers (vectorizer transforms to TF-IDF features)
    # .transform() converts NEW text (don't use fit_transform here!)
    features = vectorizer.transform([cleaned])
    
    # Step 3: Get the predicted class label
    prediction = model.predict(features)[0]
    
    # Step 4: Get probability for each class (how confident is the model?)
    # .predict_proba() returns a list of probabilities for each class
    # model.classes_ gives us the class names in the same order
    probabilities = dict(zip(
        model.classes_,
        model.predict_proba(features)[0]
    ))
    
    return prediction, probabilities


def predict_batch(sentences, model, vectorizer):
    """
    Predict sentiment for multiple sentences at once.
    Returns a list of (sentence, prediction, probabilities) tuples.
    """
    results = []
    for sentence in sentences:
        pred, probs = predict_single(sentence, model, vectorizer)
        results.append((sentence, pred, probs))
    return results


# ─────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────

# Emoji for each sentiment — makes output more readable
EMOJI = {
    'Positive': '😊',
    'Negative': '😡',
    'Neutral':  '😐',
    'Mixed':    '🤔'
}

# Color bars to visually show probability (like a simple chart in terminal)
def probability_bar(value, bar_length=20):
    """
    Create a simple text progress bar.
    Example: value=0.75 → [███████████████     ] 75.0%
    """
    filled = int(value * bar_length)
    bar = '█' * filled + '░' * (bar_length - filled)
    return f"[{bar}] {value * 100:.1f}%"


def display_single_result(text, prediction, probabilities):
    """Print a nicely formatted result for one sentence."""
    print("\n" + "─" * 50)
    print(f"  📝 Input:  {text}")
    print(f"  🎯 Predicted Sentiment: {EMOJI[prediction]} {prediction}")
    print("\n  📊 Confidence for each class:")
    
    # Sort by probability (highest first) so most likely is shown first
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    
    for label, prob in sorted_probs:
        bar = probability_bar(prob)
        print(f"     {label:<10} {bar}")
    
    print("─" * 50)


# ─────────────────────────────────────────────
# MAIN CLI MENU
# ─────────────────────────────────────────────

def main():
    """Main menu system for the prediction interface."""
    
    print("\n" + "=" * 50)
    print("  🤖 SENTIMENT ANALYSIS SYSTEM")
    print("  Multi-Class: Positive | Negative | Neutral | Mixed")
    print("=" * 50)
    
    # Load the saved model once at the start
    print("\n⏳ Loading model...")
    model, vectorizer = load_model()
    print("✅ Model loaded successfully!\n")
    
    # Keep showing the menu until user chooses to exit
    while True:
        print("\n📌 MAIN MENU")
        print("  1. Predict single sentence")
        print("  2. Predict multiple sentences (batch)")
        print("  3. Export batch results to CSV")
        print("  4. Exit")
        
        # Get user's menu choice
        choice = input("\nEnter your choice (1-4): ").strip()
        
        # ── Option 1: Single Sentence ──
        if choice == '1':
            text = input("\n📝 Enter your sentence: ").strip()
            
            if not text:
                print("⚠️  Please enter a valid sentence.")
                continue
            
            prediction, probabilities = predict_single(text, model, vectorizer)
            display_single_result(text, prediction, probabilities)
        
        # ── Option 2: Batch Prediction ──
        elif choice == '2':
            print("\n📝 Enter sentences one by one.")
            print("   (Press ENTER on an empty line when done)\n")
            
            sentences = []
            while True:
                sentence = input(f"  Sentence {len(sentences) + 1}: ").strip()
                if not sentence:
                    break
                sentences.append(sentence)
            
            if not sentences:
                print("⚠️  No sentences entered.")
                continue
            
            print(f"\n🔍 Analyzing {len(sentences)} sentences...\n")
            results = predict_batch(sentences, model, vectorizer)
            
            for text, pred, probs in results:
                display_single_result(text, pred, probs)
        
        # ── Option 3: Export to CSV ──
        elif choice == '3':
            print("\n📝 Enter sentences to analyze and export.")
            print("   (Press ENTER on an empty line when done)\n")
            
            sentences = []
            while True:
                sentence = input(f"  Sentence {len(sentences) + 1}: ").strip()
                if not sentence:
                    break
                sentences.append(sentence)
            
            if not sentences:
                print("⚠️  No sentences entered.")
                continue
            
            # Run predictions
            results = predict_batch(sentences, model, vectorizer)
            
            # Build a list of dictionaries for each result
            # Each dict = one row in the CSV
            rows = []
            for text, pred, probs in results:
                row = {
                    'text': text,
                    'predicted_sentiment': pred,
                    'positive_prob':  round(probs.get('Positive', 0), 4),
                    'negative_prob':  round(probs.get('Negative', 0), 4),
                    'neutral_prob':   round(probs.get('Neutral', 0), 4),
                    'mixed_prob':     round(probs.get('Mixed', 0), 4),
                }
                rows.append(row)
            
            # Convert to DataFrame and save as CSV
            results_df = pd.DataFrame(rows)
            output_file = 'predictions_output.csv'
            results_df.to_csv(output_file, index=False)
            
            print(f"\n✅ Results exported to '{output_file}'")
            print(f"   {len(rows)} sentences analyzed and saved.")
        
        # ── Option 4: Exit ──
        elif choice == '4':
            print("\n👋 Goodbye! Thanks for using Sentiment Analyzer.\n")
            break
        
        else:
            print("⚠️  Invalid choice. Please enter 1, 2, 3, or 4.")


# This line means: only run main() if we run THIS file directly
# (not if another file imports from this file)
if __name__ == '__main__':
    main()
