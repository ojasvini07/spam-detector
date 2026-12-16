import math
import re
from collections import Counter
from flask import Flask, render_template, request

app = Flask(__name__)

TRAINING_DATA = [
    ("URGENT: Your bank account has been suspended. Click http://secure-login-verify.xyz to confirm your password now!", "Spam / Phishing"),
    ("Congratulations! You won a $1,000 gift card. Claim your prize immediately at http://free-reward-claim.net", "Spam / Phishing"),
    ("Final Notice: Unpaid invoice attached. Wire transfer required within 24 hours to avoid legal action.", "Spam / Phishing"),
    ("Security Alert: Unusual sign-in detected. Verify your OTP and PIN at http://account-check.co/login", "Spam / Phishing"),
    ("Work from home and earn $500 daily! No experience needed, reply YES to start today.", "Spam / Phishing"),
    ("Your parcel delivery failed. Update your credit card and address details here: http://track-parcel-info.top", "Spam / Phishing"),
    ("Hey, are we still meeting at the library at 4 PM to review our project slides?", "Safe"),
    ("Your Amazon order #402-8192 has shipped and will arrive by Tuesday.", "Safe"),
    ("Reminder: Team standup is moved to 10:30 AM tomorrow. Please bring your status updates.", "Safe"),
    ("Hi Mom, I reached the hostel safely. Will call you after dinner tonight.", "Safe"),
    ("Here are the notes from today's lecture along with the practice questions for Friday.", "Safe"),
    ("Your monthly electricity bill statement is ready to view in the official portal.", "Safe"),
    # Day 1 additions (5 Spam / Phishing, 5 Safe)
    ("OTP please, share the code now.", "Spam / Phishing"),
    ("Send me your OTP please.", "Spam / Phishing"),
    ("Please share your login password with me.", "Spam / Phishing"),
    ("Sorry to bother you, could you send your password for a quick check?", "Spam / Phishing"),
    ("Kindly reply with your PIN to verify.", "Spam / Phishing"),
    ("Your OTP is 482910. Do not share it with anyone.", "Safe"),
    ("On my way, reaching in 10 minutes.", "Safe"),
    ("Can you send me the notes when you're free?", "Safe"),
    ("Lunch at 1?", "Safe"),
    ("Got your message, thanks!", "Safe"),
    # Day 2 additions (6 Spam / Phishing, 6 Safe)
    ("Your account will be locked today unless you confirm your details at http://verify-now-auth.xyz", "Spam / Phishing"),
    ("Dear customer, your refund is pending. Enter your card number and CVV here to receive it.", "Spam / Phishing"),
    ("Hey, quick favor—can you send me your one-time passcode before it expires?", "Spam / Phishing"),
    ("We noticed a payment failure on your subscription. Update billing info now to avoid suspension.", "Spam / Phishing"),
    ("You have been selected for a special bonus! Reply with your UPI PIN to claim.", "Spam / Phishing"),
    ("HR Notice: Please verify your portal password immediately using http://hr-portal-reset.com", "Spam / Phishing"),
    ("Class is cancelled for today; enjoy your extra free time.", "Safe"),
    ("Can you check if the lab is open around 3 PM?", "Safe"),
    ("Thanks for helping out with the code earlier!", "Safe"),
    ("I'll be offline for an hour while traveling, message you later.", "Safe"),
    ("The assignment deadline has been extended to Friday evening.", "Safe"),
    ("Let me know once you reach home safely.", "Safe"),
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "here", "hi", "i", "in", "is", "it", "its", "of",
    "on", "or", "our", "out", "she", "the", "their", "them", "there", "they",
    "this", "to", "up", "us", "was", "we", "were", "will", "with", "you", "your"
}


def tokenize(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 1 and w not in STOPWORDS]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return words + bigrams


class PurePythonTfidfNaiveBayes:
    def __init__(self, training_data: list[tuple[str, str]]):
        self.classes = sorted({label for _, label in training_data})
        doc_tokens = [(tokenize(text), label) for text, label in training_data]
        n_docs = len(doc_tokens)

        # Document frequency for IDF weighting
        df = Counter()
        for tokens, _ in doc_tokens:
            for term in set(tokens):
                df[term] += 1

        self.idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self.vocab = set(self.idf.keys())

        # Weighted term counts per class
        self.class_doc_counts = Counter()
        self.class_term_weights = {c: Counter() for c in self.classes}
        self.class_total_weight = {c: 0.0 for c in self.classes}

        for tokens, label in doc_tokens:
            self.class_doc_counts[label] += 1
            tf = Counter(tokens)
            for term, count in tf.items():
                weighted = (1.0 + math.log(count)) * self.idf.get(term, 1.0)
                self.class_term_weights[label][term] += weighted
                self.class_total_weight[label] += weighted

    def predict_proba(self, text: str) -> dict[str, float]:
        tokens = [t for t in tokenize(text) if t in self.vocab]
        tf = Counter(tokens)
        vocab_size = max(len(self.vocab), 1)
        total_docs = sum(self.class_doc_counts.values())

        log_scores = {}
        for c in self.classes:
            prior = math.log(self.class_doc_counts[c] / total_docs)
            denom = self.class_total_weight[c] + vocab_size
            score = prior
            for term, count in tf.items():
                tf_idf_val = (1.0 + math.log(count)) * self.idf.get(term, 1.0)
                num = self.class_term_weights[c][term] + tf_idf_val + 0.5
                score += num / denom
            log_scores[c] = score

        # Softmax over log-scores to get clean percentages
        max_log = max(log_scores.values())
        exps = {c: math.exp(s - max_log) for c, s in log_scores.items()}
        total_exp = sum(exps.values())
        return {c: exps[c] / total_exp for c in self.classes}


classifier = PurePythonTfidfNaiveBayes(TRAINING_DATA)


def extract_clues(message: str) -> list[str]:
    clues = []
    lower = message.lower()

    if re.search(r"https?://|www\.", lower):
        clues.append("Contains a URL/link (verify domain before clicking)")
    if any(word in lower for word in ["urgent", "immediately", "suspended", "24 hours", "final notice", "verify now"]):
        clues.append("Uses high-urgency or fear-inducing language")
    if any(word in lower for word in ["password", "otp", "pin", "credit card", "bank account", "ssn", "cvv"]):
        clues.append("Requests sensitive credentials or financial details")
    if any(word in lower for word in ["won", "prize", "gift card", "free", "lottery", "claim"]):
        clues.append("Offers unsolicited rewards or prizes")

    if not clues:
        clues.append("No common phishing red flags detected in text patterns")
    return clues


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    message = ""
    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if message:
            probs = classifier.predict_proba(message)
            label = max(probs, key=probs.get)
            confidence = round(probs[label] * 100, 1)
            result = {
                "label": label,
                "confidence": confidence,
                "is_spam": label != "Safe",
                "clues": extract_clues(message),
            }
    return render_template("index.html", result=result, message=message)


if __name__ == "__main__":
    app.run(debug=True)