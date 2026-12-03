
import streamlit as st
import joblib
import re

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Text cleaning function
def clean_text(text):

    text = text.lower()

    text = re.sub(r'http\S+|www\S+', '', text)

    text = re.sub(r'\S+@\S+', '', text)

    text = re.sub(r'[^a-z\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Application title
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧"
)

st.title("Email Spam Detector")

st.write(
    "Enter an email message below to check "
    "whether it is Spam or Genuine."
)

# Email input
email = st.text_area(
    "Enter your email message:",
    height=180,
    placeholder="Paste your email message here..."
)

# Prediction button
if st.button("Check Email"):

    if email.strip() == "":
        st.warning("Please enter an email message.")

    else:

        # Clean the input
        cleaned_email = clean_text(email)

        # Convert into TF-IDF features
        email_vector = tfidf.transform([cleaned_email])

        # Predict category
        prediction = model.predict(email_vector)[0]

        # Get predicted class probability
        probabilities = model.predict_proba(email_vector)[0]
        confidence = max(probabilities) * 100

        # Display result
        spam_probability = probabilities[1] * 100
        genuine_probability = probabilities[0] * 100

        if prediction == 1:
            st.error("SPAM EMAIL DETECTED!")
        else:
            st.success("NOT SPAM - GENUINE EMAIL")

        st.subheader("Prediction Analysis")

        st.write(f"Spam Probability: {spam_probability:.2f}%")
        st.progress(float(probabilities[1]))

        st.write(f"Genuine Email Probability: {genuine_probability:.2f}%")
        st.progress(float(probabilities[0]))

        st.caption(
            "These probabilities are model estimates, not guarantees. "
            "Review the email before taking action."
        )

st.divider()

st.caption("Developed using Python, NLP and Machine Learning.")
