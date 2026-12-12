# 🛡️ Spam & Phishing Detector

A Flask web application that classifies messages and emails as **Spam / Phishing** or **Safe** and highlights red-flag indicators using a pure-Python TF-IDF and Multinomial Naive Bayes implementation.

---

## 🛠️ Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)

---

## ✨ Features

- **Message Classification:** Analyzes text messages and emails and labels them as **Spam / Phishing** or **Safe**.
- **Red-Flag Clue Highlighting:** Surfaces suspicious words and phishing indicators found in the checked message.
- **Self-Contained Pure-Python Classifier:** Runs TF-IDF and Multinomial Naive Bayes directly in `app.py` without external ML binary dependencies.
- **Offline Local Execution:** Runs locally through a Flask server and works offline once started.
- **Expandable Training Data:** Lets you add more labeled examples in `app.py` over time to improve classification accuracy.

---

## 📁 Project Structure

```text
├── .gitignore          # Python, virtual environment, and cache ignore rules
├── app.py              # Flask backend and TF-IDF + Multinomial Naive Bayes classifier
├── templates/
│   └── index.html      # Web interface for entering and inspecting messages
└── README.md           # Project documentation
