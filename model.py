# model.py
# This is the main file - it trains the model, evaluates it, and saves it
# Run this file ONCE to train and save the model

# ─────────────────────────────────────────────
# IMPORTS - Loading all the tools we need
# ─────────────────────────────────────────────

import pandas as pd                  # pandas = works with tables/spreadsheets (our dataset)
import matplotlib.pyplot as plt      # matplotlib = draws charts and graphs
import seaborn as sns                # seaborn = prettier charts (built on matplotlib)
import joblib                        # joblib = saves/loads our trained model to a file

from sklearn.model_selection import train_test_split   # Splits data into train and test sets
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text to numbers
from sklearn.linear_model import LogisticRegression    # The ML model we'll train
from sklearn.metrics import (
    accuracy_score,        # How many % we got right overall
    classification_report, # Detailed Precision, Recall, F1 for each class
    confusion_matrix       # Table showing what we predicted vs actual
)

from utils import clean_text, clean_batch  # Our custom cleaning functions


# ─────────────────────────────────────────────
# STEP 1: LOAD THE DATASET
# ─────────────────────────────────────────────

print("=" * 55)
print("  MULTI-CLASS SENTIMENT ANALYSIS - TRAINING")
print("=" * 55)

print("\n📂 Step 1: Loading dataset...")

# pd.read_csv reads our CSV file into a "DataFrame" (like an Excel table in Python)
df = pd.read_csv('dataset.csv')

# .strip() removes any accidental spaces from text and sentiment columns
df['text'] = df['text'].str.strip()
df['sentiment'] = df['sentiment'].str.strip()

print(f"   ✅ Loaded {len(df)} sentences")
print(f"   📊 Sentiment distribution:")

# value_counts() counts how many of each label we have
print(df['sentiment'].value_counts().to_string())


# ─────────────────────────────────────────────
# STEP 2: PREPROCESS / CLEAN THE TEXT
# ─────────────────────────────────────────────

print("\n🧹 Step 2: Cleaning text...")

# Apply our clean_text function to every row in the 'text' column
# .apply() runs a function on each item in the column
df['cleaned_text'] = df['text'].apply(clean_text)

# Let's see an example of before vs after cleaning
print("   Example before cleaning:", df['text'][0])
print("   Example after  cleaning:", df['cleaned_text'][0])


# ─────────────────────────────────────────────
# STEP 3: FEATURE ENGINEERING (Text → Numbers)
# ─────────────────────────────────────────────

print("\n🔢 Step 3: Converting text to numbers (TF-IDF)...")

# ML models can't understand words — they only understand numbers
# TF-IDF (Term Frequency - Inverse Document Frequency) converts text to a number matrix
#
# Simple idea: words that appear OFTEN in one document but RARELY across all documents
# are more "important" for that document
#
# max_features=5000 means: only use the 5000 most important words
# ngram_range=(1,2) means: use single words AND pairs of words
#   e.g., "not good" stays together instead of becoming "not" and "good" separately
#   This helps capture meaning better!

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# X = our input features (the cleaned text converted to numbers)
# y = our labels/answers (Positive, Negative, Neutral, Mixed)
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['sentiment']

print(f"   ✅ Created feature matrix: {X.shape[0]} sentences × {X.shape[1]} features")


# ─────────────────────────────────────────────
# STEP 4: SPLIT DATA INTO TRAIN AND TEST
# ─────────────────────────────────────────────

print("\n✂️  Step 4: Splitting data (80% train, 20% test)...")

# We split our data so we can test on data the model has NEVER seen before
# This is honest evaluation - like using past exam questions to study, then a NEW exam to test
#
# test_size=0.2 → 20% goes to testing, 80% for training
# random_state=42 → fixes the random split so results are the same every time you run it
# stratify=y → ensures all 4 classes are proportionally represented in both sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"   ✅ Training set: {X_train.shape[0]} sentences")
print(f"   ✅ Testing set:  {X_test.shape[0]} sentences")


# ─────────────────────────────────────────────
# STEP 5: TRAIN THE MODEL
# ─────────────────────────────────────────────

print("\n🤖 Step 5: Training Logistic Regression model...")

# Logistic Regression is a classic ML algorithm for classification
# Despite the name "regression", it works for classification tasks
#
# max_iter=1000 → allow 1000 rounds of learning (more = more accurate but slower)
# C=1.0 → controls how strongly the model fits the training data
# solver='lbfgs' → the math method used internally to optimize
# multi_class='multinomial' → tells it we have MORE than 2 classes

model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    solver='lbfgs',
    random_state=42
)

# .fit() is the actual "learning" step — the model studies the training data
model.fit(X_train, y_train)

print("   ✅ Model trained successfully!")


# ─────────────────────────────────────────────
# STEP 6: EVALUATE THE MODEL
# ─────────────────────────────────────────────

print("\n📊 Step 6: Evaluating model performance...")

# .predict() uses the trained model to make predictions on test data
y_pred = model.predict(X_test)

# Calculate overall accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n   🎯 Overall Accuracy: {accuracy * 100:.1f}%")

# Detailed report showing precision, recall, F1 for each class
# Precision = Of all the times we said "Positive", how many were actually Positive?
# Recall    = Of all actual Positives, how many did we correctly find?
# F1-Score  = Balance between Precision and Recall (higher = better)

print("\n   📋 Detailed Classification Report:")
print("   " + "-" * 52)
report = classification_report(y_test, y_pred)
# Add indentation to each line for prettier printing
for line in report.split('\n'):
    print("   " + line)


# ─────────────────────────────────────────────
# STEP 7: CONFUSION MATRIX VISUALIZATION
# ─────────────────────────────────────────────

print("\n📉 Step 7: Generating confusion matrix chart...")

# The confusion matrix shows:
# - Rows = What the ACTUAL label was
# - Columns = What we PREDICTED
# - Diagonal (top-left to bottom-right) = correct predictions
# - Off-diagonal = mistakes (tells us what we confused with what)

cm = confusion_matrix(y_test, y_pred, labels=['Positive', 'Negative', 'Neutral', 'Mixed'])

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,          # Show numbers in each cell
    fmt='d',             # Format as integers
    cmap='Blues',        # Color scheme
    xticklabels=['Positive', 'Negative', 'Neutral', 'Mixed'],
    yticklabels=['Positive', 'Negative', 'Neutral', 'Mixed']
)
plt.title('Confusion Matrix\n(Rows = Actual, Columns = Predicted)', fontsize=13)
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)  # Save as image file
plt.close()
print("   ✅ Saved: confusion_matrix.png")


# ─────────────────────────────────────────────
# STEP 8: SAVE THE TRAINED MODEL
# ─────────────────────────────────────────────

print("\n💾 Step 8: Saving model and vectorizer...")

# We save both the model AND the vectorizer
# Why both? Because when we load the model later, we also need the same vectorizer
# to convert new text into numbers the SAME way as during training

joblib.dump(model, 'model.pkl')           # Save the trained model
joblib.dump(vectorizer, 'vectorizer.pkl') # Save the text-to-numbers converter

print("   ✅ Saved: model.pkl")
print("   ✅ Saved: vectorizer.pkl")

print("\n" + "=" * 55)
print("  ✅ TRAINING COMPLETE! Model is ready to use.")
print("  ▶  Now run: python predict.py")
print("=" * 55)
