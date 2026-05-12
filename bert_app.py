# ====================================
# Professional Spam Classifier App
# ====================================

import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ==============================
# Load Dataset
# ==============================

df = pd.read_csv(
    "sms.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Convert labels into numbers
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# ==============================
# Prepare Data
# ==============================

X = df['message']
y = df['label']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words='english',
    lowercase=True
)

X_vectorized = vectorizer.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# ==============================
# Train Model
# ==============================

model = MultinomialNB()

model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

# ==============================
# Sidebar Navigation
# ==============================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Go To",
    ["Spam Checker", "About Project"]
)

# ==============================
# Spam Checker Page
# ==============================

if page == "Spam Checker":

    st.title("📧 AI Spam Message Classifier")

    st.success(f"✅ Model Accuracy: {accuracy:.2f}")

    st.write("Enter a message below to check whether it is spam or safe.")

    # User Input
    user_input = st.text_area(
        "Enter Message"
    )

    # Predict Button
    if st.button("Check Message"):

        if user_input.strip() == "":
            st.warning("⚠ Please enter a message.")

        else:

            # Transform text
            input_data = vectorizer.transform([user_input])

            # Prediction
            prediction = model.predict(input_data)

            # Probability
            probability = model.predict_proba(input_data)

            spam_prob = probability[0][1]

            st.subheader("Prediction Result")

            # Output Logic
            if spam_prob >= 0.70:

                st.error("🚨 Spam Message")
                st.write(f"Spam Probability: {spam_prob:.2%}")

            elif spam_prob >= 0.40:

                st.warning("⚠ Suspicious Message")
                st.write(f"Spam Probability: {spam_prob:.2%}")

            else:

                st.success("✅ Safe Message")
                st.write(f"Spam Probability: {spam_prob:.2%}")

    # ==============================
    # Top Spam Words
    # ==============================

    st.subheader("🔥 Common Spam Words")

    feature_names = vectorizer.get_feature_names_out()

    top_words = sorted(
        zip(model.feature_log_prob_[1], feature_names),
        reverse=True
    )[:10]

    for score, word in top_words:
        st.write("•", word)

# ==============================
# About Project Page
# ==============================

if page == "About Project":

    st.title("📧 About This Project")

    st.write("""
    This project detects spam messages using
    Natural Language Processing (NLP)
    and Machine Learning.
    """)

    st.subheader("🛠 Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - TF-IDF Vectorization
    - Naive Bayes Algorithm
    - Scikit-learn
    """)

    st.subheader("🚀 Features")

    st.write("""
    ✅ Spam Detection  
    ✅ Suspicious Message Detection  
    ✅ Probability Prediction  
    ✅ Real-Time Analysis  
    ✅ Professional Web Interface  
    """)

    st.subheader("🧠 NLP Concepts Used")

    st.write("""
    - Text Vectorization
    - TF-IDF
    - Text Classification
    - Probability Prediction
    """)

    st.subheader("👨‍💻 Developer")

    st.write("""
    Developed as an NLP learning project using Python and Streamlit.
    """)