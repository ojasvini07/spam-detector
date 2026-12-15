# 🛡️ Spam & Phishing Detector

A Flask web application that classifies messages and emails as **Spam / Phishing** or **Safe** and highlights red-flag indicators using a pure-Python TF-IDF and Multinomial Naive Bayes implementation.

---

## 🛠️ Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)

---

## 🎨 UI & UX Highlights

- **Modernized Lavender Dashboard:** Upgraded from a basic layout into a clean, card-based interface with clear visual hierarchy and zero external build tools.
- **Message & Email Modes:** Switch smoothly between **Check Message** and **Check Email** tabs with tailored input prompts.
- **Clearer Result Feedback:** Displays the classification label, confidence percentage, color-coded status styling (**Safe** vs. **Spam / Phishing**), and detected clues.
- **Responsive Layout:** Designed to stay clean and readable across desktop, tablet, and mobile viewports.

---

## ✨ Features

- **Message & Email Classification:** Analyzes text messages and emails and labels them as **Spam / Phishing** or **Safe**.
- **Red-Flag Clue Highlighting:** Surfaces suspicious patterns such as links, urgency phrasing, and OTP/password/PIN requests.
- **Self-Contained Pure-Python Classifier:** Runs TF-IDF and Naive Bayes directly in `app.py` with unigram and bigram tokenization and no external ML binary dependencies.
- **Offline Local Execution:** Runs locally through a Flask server and works offline once started.
- **Balanced Incremental Training Data:** Expanded from 12 to **22 balanced examples (11 Spam / Phishing, 11 Safe)** on Day 1 to better cover short messages and polite credential requests, with a Day 2 balanced batch planned next.

---

## 📁 Project Structure

```text
├── .gitignore          # Python, virtual environment, and cache ignore rules
├── app.py              # Flask backend, TRAINING_DATA, and TF-IDF + Naive Bayes classifier
├── templates/
│   └── index.html      # Responsive lavender web UI for checking messages and emails
└── README.md           # Project documentation
