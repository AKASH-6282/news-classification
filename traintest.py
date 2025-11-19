import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
import pickle

# -------------------------------------------------------
# 1. Load dataset correctly
# -------------------------------------------------------
fake_df = pd.read_csv(r"C:\Users\LOQ\Downloads\archive (9)\Fake.csv")
true_df = pd.read_csv(r"C:\Users\LOQ\Downloads\archive (9)\True.csv")

df = pd.concat([fake_df.assign(label=0), true_df.assign(label=1)], ignore_index=True)

print("Dataset loaded successfully!")
print(df.head())

# -------------------------------------------------------
# 2. Split data
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# -------------------------------------------------------
# 3. TF-IDF Vectorizer
# -------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------------------------------
# 4. Model Training
# -------------------------------------------------------
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train_vec, y_train)

# Test accuracy
accuracy = model.score(X_test_vec, y_test)
print(f"Model Accuracy: {accuracy:.4f}")

# -------------------------------------------------------
# 5. Save the model and vectorizer properly
# -------------------------------------------------------
with open("news_fake_real_model.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("Model saved as news_fake_real_model.pkl")
