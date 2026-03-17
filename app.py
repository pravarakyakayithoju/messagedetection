from flask import Flask, render_template, request
import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download('punkt')
nltk.download('stopwords')

app = Flask(__name__)

MODEL_PATH = "./model/saved_model"
ENCODER_PATH = "./model/saved_model/label_encoder.pkl"

# Load model and tokenizer once
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(text.lower())
    filtered = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(filtered)

def predict(text):
    preprocessed = preprocess(text)
    inputs = tokenizer(preprocessed, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_label_id = torch.argmax(outputs.logits, dim=1).item()
        return label_encoder.inverse_transform([predicted_label_id])[0]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    user_input = ""
    if request.method == "POST":
        user_input = request.form["user_input"]
        prediction = predict(user_input)
    return render_template("index.html", prediction=prediction, user_input=user_input)

if __name__ == "__main__":
    app.run(debug=True)
