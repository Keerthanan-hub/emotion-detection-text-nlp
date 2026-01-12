# ============================================
# AI-Powered Emotion Detection from Text
# ============================================

# ---------- 1. Import Required Libraries ----------
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------- 2. Download NLTK Resources ----------
nltk.download('stopwords')
nltk.download('wordnet')

# ---------- 3. Dataset Collection ----------
data = {
    "text": [
        "I am very happy today",
        "Feeling so sad and lonely",
        "I am extremely angry",
        "I am scared of the exam",
        "Everything is normal",
        "Bahut khush hoon aaj",
        "Bahut dukhi hoon",
        "Mujhe gussa aa raha hai",
        "Dar lag raha hai",
        "Sab theek hai"
    ],
    "emotion": [
        "happy", "sad", "angry", "fear", "neutral",
        "happy", "sad", "angry", "fear", "neutral"
    ]
}

df = pd.DataFrame(data)

# ---------- 4. Text Preprocessing ----------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Hinglish to English mapping
hinglish_dict = {
    "bahut": "very",
    "khush": "happy",
    "dukhi": "sad",
    "gussa": "angry",
    "dar": "fear",
    "hoon": "",
    "hai": "is",
    "aaj": "today",
    "raha": ""
}

def preprocess_text(text):
    text = text.lower()

    # Hinglish conversion
    words = text.split()
    words = [hinglish_dict.get(word, word) for word in words]
    text = " ".join(words)

    # Remove special characters (keep emojis untouched)
    text = re.sub(r"[^a-z\s]", "", text)

    # Tokenization
    tokens = text.split()

    # Stopwords removal + Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]

    return " ".join(tokens)

df["clean_text"] = df["text"].apply(preprocess_text)

# ---------- 5. Feature Extraction ----------
# Bag-of-Words (for academic completeness)
bow = CountVectorizer()
X_bow = bow.fit_transform(df["clean_text"])

# TF-IDF (used for training)
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df["clean_text"])
y = df["emotion"]

# ---------- 6. Train-Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- 7. Model Building ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------- 8. Model Evaluation ----------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------- 9. Emoji Emotion Mapping ----------
emoji_emotion_map = {
    "😊": "happy",
    "😄": "happy",
    "😁": "happy",
    "❤️": "happy",
    "😍": "happy",
    "😢": "sad",
    "😭": "sad",
    "💔": "sad",
    "😡": "angry",
    "😠": "angry",
    "🤬": "angry",
    "😨": "fear",
    "😱": "fear",
    "😐": "neutral",
    "😶": "neutral"
}

def detect_emoji_emotion(text):
    for emoji, emotion in emoji_emotion_map.items():
        if emoji in text:
            return emotion
    return None

# ---------- 10. Final Prediction Function ----------
def predict_emotion(user_input):
    # Emoji-based guessing
    emoji_emotion = detect_emoji_emotion(user_input)

    cleaned = preprocess_text(user_input)
    vector = tfidf.transform([cleaned])
    ml_prediction = model.predict(vector)[0]

    if emoji_emotion:
        return f"{emoji_emotion} (emoji boosted)"
    else:
        return ml_prediction

# ---------- 11. Example Predictions ----------
samples = [
    "I am very happy 😊",
    "Bahut dukhi hoon 😢",
    "I am feeling angry 😡",
    "Dar lag raha hai 😨",
    "Everything is fine 😐"
]

print("\nSample Predictions:")
for text in samples:
    print(f"{text} → {predict_emotion(text)}")

# ---------- 12. User Input ----------
print("\nEnter your own sentence:")
user_text = input()
print("Predicted Emotion:", predict_emotion(user_text))
