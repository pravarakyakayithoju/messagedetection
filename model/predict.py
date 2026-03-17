import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

MODEL_PATH = "./saved_model"  
ENCODER_PATH = "./saved_model/label_encoder.pkl"
user_input = "My Husband Beats Me Frequently, Wife Tells Court |  "  

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(text.lower())
    filtered = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(filtered)

preprocessed_text = preprocess(user_input)

inputs = tokenizer(preprocessed_text, return_tensors="pt", truncation=True, padding=True)
with torch.no_grad():
    outputs = model(**inputs)
    predicted_label_id = torch.argmax(outputs.logits, dim=1).item()
    predicted_label = label_encoder.inverse_transform([predicted_label_id])[0]

print(f"\n Input Text:\n{user_input}")
print(f"\n Predicted Category: **{predicted_label}**")
