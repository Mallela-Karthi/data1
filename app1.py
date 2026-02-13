from flask import Flask, render_template, request, redirect, url_for, session, flash
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from textblob import TextBlob

app = Flask(__name__)
app.secret_key = "super_secret_key"  # needed for session management

# Load model and tokenizer
model = load_model("monkeypox_cnn_model.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100  # same as used during training

# Dummy credentials (can connect DB later)
USER_CREDENTIALS = {
    "admin": "1234"
}

# -------------------- LOGIN PAGE --------------------
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if USER_CREDENTIALS.get(username) == password:
            session['user'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password!', 'error')
            return render_template('login.html')
    return render_template('login.html')

# -------------------- LOGOUT ROUTE --------------------
@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('You have been logged out successfully!', 'info')
    return redirect(url_for('login'))

# -------------------- HOME PAGE --------------------
@app.route('/home')
def home():
    if 'user' not in session:
        flash('Please log in first!', 'warning')
        return redirect(url_for('login'))
    return render_template('index.html', user=session['user'], emotion=None)

# -------------------- PREDICTION ROUTE --------------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        flash('Please log in first!', 'warning')
        return redirect(url_for('login'))

    tweet = request.form['tweet']
    
    # Tokenize and pad
    tweet_seq = tokenizer.texts_to_sequences([tweet])
    tweet_pad = pad_sequences(tweet_seq, maxlen=max_len, padding='post')

    # CNN prediction
    prediction = model.predict(tweet_pad)
    predicted_class = np.argmax(prediction)

    emotions = {0: 'negative', 1: 'neutral', 2: 'positive'}
    cnn_emotion = emotions.get(predicted_class, 'Unknown')

    # Hybrid check with TextBlob
    polarity = TextBlob(tweet).sentiment.polarity
    if polarity > 0.02:
        emotion = 'positive'
    elif polarity < -0.1:
        emotion = 'negative'
    else:
        emotion = cnn_emotion

    return render_template('index.html', tweet=tweet, emotion=emotion, user=session['user'])

# -------------------- RUN APP --------------------
if __name__ == '__main__':
    app.run(debug=True)
