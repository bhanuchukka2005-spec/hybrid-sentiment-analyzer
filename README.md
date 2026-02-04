# 💬 Hybrid Sentiment Analyzer (Streamlit App)

## 🎯 Overview
A Streamlit-based NLP application that analyzes user feedback and classifies it into
**Positive**, **Negative**, or **Neutral** sentiment.

This project uses a **hybrid ensemble approach** combining:
- VADER Sentiment Analysis
- TextBlob (enhanced with negation handling)
- Custom domain-specific lexicons

Supports:
- Single text analysis
- Bulk CSV sentiment analysis

Ideal for **college mini-projects**, **NLP demos**, and **resume projects**.

---

## ⚙️ Tech Stack
- Python
- Streamlit
- NLTK (VADER)
- TextBlob
- Pandas
- Matplotlib
- Scikit-learn

---

## 🚀 How to Run Locally

## 1️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate      # Windows
# OR
source venv/bin/activate   # macOS/Linux

## 2️⃣ Install Dependencies
pip install -r requirements.txt

## 3️⃣ Run the App
streamlit run app.py
