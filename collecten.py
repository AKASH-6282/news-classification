import pandas as pd
import numpy as np
import re
import joblib
import nltk
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

# NLTK downloads
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer



# ===============================
# 1. LOAD DATA
# ===============================
fake = pd.read_csv(r"C:\Users\LOQ\Downloads\archive (9)\Fake.csv")
true = pd.read_csv(r"C:\Users\LOQ\Downloads\archive (9)\True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true], ignore_index=True)
df.to_csv("news_dataset.csv", index=False)

print("Dataset loaded successfully!")
print(df.head())


# ===============================
# 2. CLEANING FUNCTION
# ===============================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)


# ===============================
# 3. SPLIT DATA
# ===============================
X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# ===============================
# 4. MODEL PIPELINE (SIMPLE & FAST)
# ===============================

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.9,
        min_df=5
    )),
    ("clf", LogisticRegression(max_iter=1000, solver="liblinear"))
])

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# ===============================
# 5. EVALUATION
# ===============================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))


# ===============================
# 6. CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["FAKE", "REAL"])
plt.yticks([0, 1], ["FAKE", "REAL"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.show()


# ===============================
# 7. SAVE MODEL
# ===============================
joblib.dump(model, "news_fake_real_model.pkl")
print("\nModel saved as news_fake_real_model.pkl")
