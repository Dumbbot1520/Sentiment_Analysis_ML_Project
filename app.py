# app.py

import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load model and vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Preprocessing function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(tokens)

# Streamlit UI
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review and find out if it’s positive or negative.")

user_input = st.text_area("Movie Review:")

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        processed = preprocess_text(user_input)
        vec_input = vectorizer.transform([processed])
        prediction = model.predict(vec_input)[0]
        probability = model.predict_proba(vec_input)[0]

        sentiment = "Positive 😊" if prediction == 1 else "Negative 😠"
        st.subheader(f"Sentiment: {sentiment}")
        st.write(f"Confidence: {max(probability)*100:.2f}%")
    else:
        st.warning("Please enter a review.")
