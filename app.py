import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load Model and Files
# -----------------------------
model = load_model("lstm_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("max_len.pkl", "rb") as f:
    max_len = pickle.load(f)

# Create reverse dictionary
index_to_word = {index: word for word, index in tokenizer.word_index.items()}

# -----------------------------
# Prediction Function
# -----------------------------
def predict_next_word(text):

    seq = tokenizer.texts_to_sequences([text])[0]
    seq = pad_sequences([seq], maxlen=max_len-1, padding='pre')

    prediction = model.predict(seq, verbose=0)

    predicted_index = np.argmax(prediction)

    return index_to_word.get(predicted_index, "Word not found")

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Next Word Prediction using LSTM")

st.write("Enter a sentence and the AI will predict the next word.")

user_input = st.text_input("Enter Text")

if st.button("Predict Next Word"):

    if user_input.strip() == "":
        st.warning("Please enter some text")

    else:
        result = predict_next_word(user_input)

        st.success("Predicted Next Word:")
        st.write(result)