# 📧 AI-Powered Spam Email & SMS Classifier

## 📌 Project Overview

The AI-Powered Spam Email & SMS Classifier is a Machine Learning application that predicts whether an Email or SMS message is **Spam** or **Not Spam**.

The project uses Natural Language Processing (NLP) techniques and a Multinomial Naive Bayes classifier trained on the SMS Spam Collection Dataset. An interactive web interface is built using Streamlit, allowing users to test messages in real time.

---

## 🚀 Features

- Detects Spam and Not Spam messages
- Machine Learning model trained using Scikit-learn
- TF-IDF Vectorization for text preprocessing
- Displays prediction confidence
- Shows Spam and Not Spam probabilities
- Detects common spam-related keywords
- User-friendly Streamlit web interface

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

---

## 📂 Dataset

**Dataset Name:** SMS Spam Collection Dataset

**Source:** UCI Machine Learning Repository

The dataset contains over 5,500 SMS messages labeled as:

- Spam
- Ham (Not Spam)

---

## ⚙️ Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Convert Labels (Ham = 0, Spam = 1)
4. TF-IDF Vectorization
5. Train-Test Split
6. Train Multinomial Naive Bayes Model
7. Evaluate Model
8. Save Model using Joblib
9. Build Streamlit Web Application

---

## 📊 Model Performance

**Algorithm Used**

- Multinomial Naive Bayes

**Accuracy**

Approximately **97.9%**

---

## 📁 Project Structure

```
Spam_Email_Classifier/
│
├── dataset/
│   └── SMSSpamCollection
│
├── app.py
├── train.py
├── spam_model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
```

---

## ▶️ How to Run the Project

### Clone the Repository

```bash
git clone https://github.com/your-username/spam-email-classifier.git
```

### Navigate to the Project Folder

```bash
cd spam-email-classifier
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## 📸 Screenshots

Add screenshots of your application inside the **screenshots** folder.

Example:

- Home Page
- Spam Prediction
- Not Spam Prediction
- Sidebar

---

## 🔮 Future Improvements

- Deep Learning (LSTM/BERT)
- Email Attachment Analysis
- Multi-language Spam Detection
- Voice Message Spam Detection
- Dark Mode UI
- Cloud Deployment

---

## 👩‍💻 Developer

**Jayasree**

CSE Student

Machine Learning Enthusiast

---

## 📜 License

This project is created for educational and learning purposes.

---

## ⭐ Acknowledgements

- UCI Machine Learning Repository
- Scikit-learn Documentation
- Streamlit Documentation