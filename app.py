import streamlit as st
import joblib

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="AI-Powered Spam Email & SMS Classifier",
    page_icon="📧",
    layout="centered"
)

# ---------------------------------
# Load Model
# ---------------------------------
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ---------------------------------
# Sidebar
# ---------------------------------
st.sidebar.title("📘 About This Project")

st.sidebar.markdown("""
### 🤖 Technologies Used
- Python
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Streamlit

### 📂 Dataset
SMS Spam Collection Dataset (UCI Machine Learning Repository)

### 🎯 Objective
Detect whether an Email or SMS message is Spam or Not Spam using Machine Learning.

### 👩‍💻 Developer
Jayasree
""")

# ---------------------------------
# Main Page
# ---------------------------------
st.title("📧 AI-Powered Spam Email & SMS Classifier")

st.write("""
This application uses a trained **Machine Learning model**
to classify Email and SMS messages as **Spam** or **Not Spam**.
""")

st.info("""
💡 Example Spam Message

Congratulations!
You have won ₹50,000.
Click here to claim your prize.
""")

# ---------------------------------
# User Input
# ---------------------------------
user_message = st.text_area(
    "✉️ Enter your Email or SMS",
    placeholder="Type or paste your message here..."
)

# ---------------------------------
# Predict
# ---------------------------------
if st.button("🔍 Predict"):

    if user_message.strip() == "":
        st.warning("Please enter a message.")

    else:

        message_vector = vectorizer.transform([user_message])

        prediction = model.predict(message_vector)

        probability = model.predict_proba(message_vector)

        spam_probability = probability[0][1] * 100
        ham_probability = probability[0][0] * 100

        st.divider()

        # Prediction Result
        if prediction[0] == 1:

            st.error("🚨 Prediction: SPAM")

            st.metric(
                "Model Confidence",
                f"{spam_probability:.2f}%"
            )

        else:

            st.success("✅ Prediction: NOT SPAM")

            st.metric(
                "Model Confidence",
                f"{ham_probability:.2f}%"
            )

        # ---------------------------------
        # Probability
        # ---------------------------------

        st.subheader("📊 Prediction Probabilities")

        st.write(f"📛 Spam Probability: **{spam_probability:.2f}%**")
        st.progress(min(int(spam_probability), 100))

        st.write(f"✅ Not Spam Probability: **{ham_probability:.2f}%**")
        st.progress(min(int(ham_probability), 100))

        # ---------------------------------
        # Potential Spam Indicators
        # ---------------------------------

        spam_keywords = [
            "free",
            "win",
            "winner",
            "won",
            "claim",
            "click",
            "offer",
            "prize",
            "cash",
            "urgent",
            "limited",
            "congratulations",
            "gift",
            "reward",
            "bonus",
            "call now",
            "subscribe",
            "selected",
            "discount"
        ]

        detected = []

        lower_message = user_message.lower()

        for word in spam_keywords:
            if word in lower_message:
                detected.append(word)

        st.divider()

        st.subheader("🔍 Potential Spam Indicators Detected")

        if detected:

            st.write(
                "The following commonly used spam-related words were found:"
            )

            for word in detected:
                st.write(f"• {word}")

        else:

            st.write(
                "No common spam keywords were detected in the message."
            )

        # ---------------------------------
        # Final Remark
        # ---------------------------------

        st.divider()

        if spam_probability >= 95:
            st.warning("⚠ This message has a very high probability of being Spam.")

        elif ham_probability >= 95:
            st.success("✔ This message appears to be safe.")

        else:
            st.info("ℹ The prediction confidence is moderate.")

# ---------------------------------
# Footer
# ---------------------------------

st.divider()

st.caption("🚀 Built with Python | Scikit-learn | Streamlit")

st.caption("Machine Learning Project - Spam Email & SMS Classifier")