# step 1
import numpy as np
import tensorflow as tf
from keras.datasets import imdb
from keras.preprocessing import sequence
from keras.models import load_model
import streamlit as st

#load the dataset
words_index = imdb.get_word_index()
reverse_word_index = {value : key for key,value in words_index.items()}

# load the model
model = load_model('simple_rnn_model.h5')

# Step 2 : Helper functions
#function to decode reviews

def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i-3,'?') for i in encoded_review])

# function to preprocess the text
def preprocess(text):
    words = text.lower().split()
    encoded_review = [words_index.get(word,2)+3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review],maxlen =500)
    return padded_review

# step 3
# Prediciton Function

def prediction_sentiment(review):
    preprocessed_input = preprocess(review)

    prediction = model.predict(preprocessed_input)

    sentiment = 'Positive' if prediction[0][0]>0.5 else 'Negative'

    return sentiment,prediction[0][0]

# streamlit app
st.title('IMDB Movie review Sentiment analysis')
st.write('Enter a movie to clssify it as positve or negative.')
# user input

user_input = st.text_area('Movie Review')

if st.button('Classify'):

    sentiment,score = prediction_sentiment(user_input)

    # display the result 
    st.write(f'Sentiment : {sentiment}')
    st.write(f'Predict score :{score:.2f}')
else:
    st.write("Enter Review.")