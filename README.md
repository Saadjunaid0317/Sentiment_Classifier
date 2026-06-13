# 🤖 Multi-Class Sentiment Analysis System

**Hasnain Karimain Educational Academy — AI Internship | Batch 10 | Task 1**

---

## 📌 What This Project Does

This project analyzes text and classifies it into **4 sentiment categories**:

| Sentiment | Emoji | Example |
|-----------|-------|---------|
| Positive  | 😊    | "This is amazing, I love it!" |
| Negative  | 😡    | "Worst experience ever, terrible!" |
| Neutral   | 😐    | "It arrived on time, works fine." |
| Mixed     | 🤔    | "Great design but terrible performance." |

---

## 📂 Project Structure

```
Sentiment_Classifier/
│
├── dataset.csv          ← 80 labeled training sentences (20 per class)
├── utils.py             ← Text cleaning functions (preprocessing)
├── model.py             ← Model training + evaluation + saves model
├── predict.py           ← Interactive prediction system (CLI menu)
├── model.pkl            ← Saved trained model (created after running model.py)
├── vectorizer.pkl       ← Saved TF-IDF vectorizer (created after running model.py)
├── confusion_matrix.png ← Visual chart of model performance
└── README.md            ← This file
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
```

### Step 2 — Download NLTK data (one time only)
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

### Step 3 — Train the model
```bash
python model.py
```
This will train the model and save `model.pkl` and `vectorizer.pkl`.

### Step 4 — Run the prediction system
```bash
python predict.py
```
This opens an interactive menu where you can:
- Predict single sentences
- Predict multiple sentences at once
- Export results to CSV

---

## 🧠 How It Works (Simple Explanation)

```
Your Text
   ↓
Clean Text (lowercase, remove stopwords, lemmatize)
   ↓
Convert to Numbers (TF-IDF Vectorizer)
   ↓
Logistic Regression Model
   ↓
Predicted Sentiment + Confidence %
```

---

## 📊 Libraries Used

| Library | Purpose |
|---------|---------|
| `pandas` | Load and work with CSV data |
| `scikit-learn` | ML model, TF-IDF, train/test split, metrics |
| `nltk` | Stopwords, lemmatization |
| `matplotlib` + `seaborn` | Confusion matrix visualization |
| `joblib` | Save and load the trained model |

---

## ✅ Bonus Features Implemented

- [x] Confusion matrix chart saved as PNG
- [x] Model saved using joblib (`model.pkl`)
- [x] Prediction probabilities displayed
- [x] Batch prediction (multiple sentences)
- [x] CLI menu system
- [x] Export results to CSV

---

*Built for AI Internship Task 1 — Sentiment Analysis*
