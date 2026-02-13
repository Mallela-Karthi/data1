
    # CNN Predict
    prediction = model.predict(tweet_pad)
    predicted_class = np.argmax(prediction)
    
    # Map label
    emotions = {0: 'negative', 1: 'neutral', 2: 'positive'}
    cnn_emotion = emotions.get(predicted_class, 'Unknown')
    
    # Hybrid TextBlob check
    polarity = TextBlob(tweet).sentiment.polarity
    if polarity > 0.02:
        emotion = 'positive'
    elif polarfrom flask import Flask, render_template, request
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from textblob import TextBlob

app = Flask(__name__)

# Load trained model & tokenizer
model = load_model("monkeypox_cnn_model.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100  # same as training

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    tweet = request.form['tweet']

    # Preprocess input
    tweet_seq = tokenizer.texts_to_sequences([tweet])
    tweet_pad = pad_sequences(tweet_seq, maxlen=max_len, padding='post')
    ity < -0.1:
        emotion = 'negative'
    else:
        emotion = cnn_emotion  # fallback to CNN prediction
    
    return render_template('index.html', tweet=tweet, emotion=emotion)

if __name__ == '__main__':
    app.run(debug=True)
