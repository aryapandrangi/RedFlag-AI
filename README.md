# 🚩 RedFlag: AI-Powered SMS Fraud Detection

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=flat-square)

**RedFlag** is a lightweight, high-precision cybersecurity tool designed to detect "Smishing" (SMS Phishing) attacks. By utilizing **Multinomial Naive Bayes** and **Natural Language Processing (NLP)**, the system analyzes semantic token patterns to distinguish between legitimate communication and malicious payloads with **98.6% accuracy**.

## ⚡ Key Features
* **Real-Time Detection:** Instantly flags suspicious messages.
* **Probabilistic Modeling:** Uses conditional probability to minimize False Positives.
* **Privacy-First:** Processes data locally without external API calls.

## 📉 Model Performance
I focused on minimizing False Negatives (spam marked as safe) to ensure user security.

![Confusion Matrix](model_performance.png)
*Figure 1: Confusion Matrix generated during the most recent training run on the SMS Spam Collection Dataset.*

## ⚙️ Technical Architecture
1. **Ingestion:** Automated fetching of the UCI Machine Learning SMS dataset.
2. **Preprocessing:** Applied **Bag-of-Words (BoW)** vectorization to convert raw text into a Document-Term Matrix.
3. **Classification:** Trained a **Multinomial Naive Bayes** classifier (ideal for discrete feature counts in text).

## 🚀 Quick Start
```bash
# 1. Clone the repository
git clone [https://github.com/YOUR_USERNAME/RedFlag-AI.git](https://github.com/YOUR_USERNAME/RedFlag-AI.git)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the engine
python3 spam_classifier.py