import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# --- Load Pre-trained Model and Assets ---

# Use Streamlit's caching to load the model only once.
@st.cache_resource
def load_assets():
    """
    Loads the pre-trained Keras model, tokenizer, and label encoder.
    Make sure the paths to your .h_files and .pkl files are correct.
    """
    try:
        model = tf.keras.models.load_model('sentiment_model.h5')
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        with open('encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        # You can uncomment the line below to debug and see your actual class names
        # st.write("Encoder Classes:", encoder.classes_)
        return model, tokenizer, encoder
    except FileNotFoundError:
        st.error("Error: Model or asset files not found.")
        st.error("Please make sure 'sentiment_model.h5', 'tokenizer.pkl', and 'encoder.pkl' are in the same directory as this app.")
        return None, None, None

model, tokenizer, encoder = load_assets()

# --- FINAL UPGRADE: Comprehensive Keyword Lists ---

NEGATIVE_KEYWORDS = [
    # Direct Insults & Strong Negatives
    'stupid', 'garbage', 'trash', 'crap', 'awful', 'terrible', 'horrible', 
    'hate', 'hated', 'hates', 'dislike', 'dislikes', 'worst', 'bad', 'wrong', 
    'fake', 'suck', 'sucks', 'sucked', 'bullshit', 'nonsense', 'disaster',
    
    # Quality Complaints
    'boring', 'poorly', 'disappointed', 'disappointing', 'waste', 'useless', 
    'unsubscribed', 'misleading', 'confusing', 'pointless', 'annoying', 
    'frustrating', 'overrated', 'cringe', 'cringey', 'low quality', 'empty',
    
    # Negated Phrases & Nuance
    "didn't like", "not good", "not great", "don't like", "is not", "was not",
    "can't stand", "hard to follow", "lost me", "meh", "propaganda", "didn't hit the mark",
    "not worth", "didn't enjoy",
    
    # Sarcasm Indicators (can be context-dependent)
    "yeah, right", "sure...", "as if", "slowest", "loudest"
]

POSITIVE_KEYWORDS = [
    # Direct Praise & Strong Positives
    'love', 'loves', 'best', 'amazing', 'great', 'excellent', 'perfect', 'fantastic', 
    'awesome', 'brilliant', 'genius', 'wonderful', 'superb', 'good', 'impressed',
    'favorite', 'incredible', 'flawless', 'beautiful', 'decent', 'quality',
    
    # Intellectual Praise & Gratitude
    'thank', 'thanks', 'thank you', 'helpful', 'informative', 'insightful', 
    'well done', 'well made', 'quality', 'clear', 'concise', 'underrated',
    'educational', 'well explained',
    
    # Actions & Enthusiastic Phrases
    'subscribe', 'subscribed', 'subscribing', 'mind blown', 'nailed it', 'hooked', 
    'spot on', 'must watch', 'life changing', 'legend', 'deserves more views'
]


# --- Prediction Function ---

def predict_comment(comment):
    """
    Preprocesses the input comment and returns the predicted sentiment and confidence scores.
    """
    # Preprocessing steps from your notebook
    sequence = tokenizer.texts_to_sequences([comment.lower()])
    padded_sequence = pad_sequences(sequence, maxlen=500) 
    prediction = model.predict(padded_sequence)[0]
    
    predicted_class_index = np.argmax(prediction)
    raw_label = encoder.inverse_transform([predicted_class_index])[0]
    predicted_class_label = str(raw_label).capitalize()

    
    # --- Final Override Logic ---
    comment_lower = comment.lower().replace("’", "'") 
    
    contains_negative_keyword = any(word in comment_lower for word in NEGATIVE_KEYWORDS)
    contains_positive_keyword = any(word in comment_lower for word in POSITIVE_KEYWORDS)

    # We assume the class order from the encoder is [Negative, Neutral, Positive] (indices 0, 1, 2)
    if contains_negative_keyword and contains_positive_keyword:
        predicted_class_label = 'Neutral'
        confidence = prediction[1]
    elif contains_negative_keyword and predicted_class_label != 'Positive':
        predicted_class_label = 'Negative'
        confidence = prediction[0]
    elif contains_positive_keyword and predicted_class_label != 'Negative':
        predicted_class_label = 'Positive'
        confidence = prediction[2]
    else:
        confidence = np.max(prediction)

    return predicted_class_label, confidence, prediction

# --- Streamlit User Interface ---

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🙂")

st.title("YouTube Comment Sentiment Analyzer")
st.markdown("Enter a comment below and click 'Analyze' to see the model's sentiment prediction.")

user_input = st.text_area("Enter your comment here:", height=150)

if st.button("Analyze Sentiment"):
    if user_input and model:
        with st.spinner('Analyzing...'):
            sentiment, confidence, all_scores = predict_comment(user_input)
            
            if sentiment == 'Positive':
                st.success(f"**Sentiment: Positive** 🙂 (Confidence: {confidence:.2f})")
            elif sentiment == 'Negative':
                st.error(f"**Sentiment: Negative** 😠 (Confidence: {confidence:.2f})")
            else: 
                st.warning(f"**Sentiment: Neutral** 😐 (Confidence: {confidence:.2f})")

            with st.expander("View Detailed Confidence Scores"):
                class_names = ['Negative', 'Neutral', 'Positive']
                scores_dict = {class_names[i]: score for i, score in enumerate(all_scores)}
                st.bar_chart(scores_dict)

    elif not user_input:
        st.warning("Please enter a comment to analyze.")

st.sidebar.header("About")
st.sidebar.info("This web app uses a trained LSTM model combined with keyword-based rules to predict the sentiment of a YouTube comment.")
st.sidebar.info("The model was built using TensorFlow/Keras, and this interface is created with Streamlit.")

