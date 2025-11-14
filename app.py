import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from gtts import gTTS
from googletrans import Translator
import tempfile
import os

# --------------- CONFIG ----------------
MODEL_PATH = "flickr8k_caption_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"
MAX_LENGTH_PATH = "max_length.pkl"
FEATURE_DIM = 2048
# ---------------------------------------

# ---- Load model, tokenizer, max_length ----
@st.cache_resource
def load_all():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    with open(MAX_LENGTH_PATH, "rb") as f:
        max_length = pickle.load(f)
    resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    return model, tokenizer, max_length, resnet

model, tokenizer, max_length, resnet_model = load_all()

# ---- Helper functions ----
def extract_features(img, resnet_model):
    image = img.convert("RGB").resize((224, 224))
    arr = np.array(image).astype(np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feature = resnet_model.predict(arr, verbose=0)
    return feature

def generate_caption(model, tokenizer, photo_feature, max_length):
    in_text = "startseq"
    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq_padded = pad_sequences([seq], maxlen=max_length, padding='post')
        yhat = model.predict([photo_feature, seq_padded], verbose=0)
        yhat_index = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat_index, None)
        if word is None:
            break
        in_text += " " + word
        if word == "endseq":
            break
    tokens = in_text.split()
    return " ".join([t for t in tokens[1:] if t != "endseq"])

# ---- Streamlit UI ----
st.set_page_config(page_title="AI Image Caption Generator", layout="centered")
st.title("🖼️ AI Image Caption Generator")
st.write("Upload an image and get captions + audio in multiple languages 🎤")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    st.info("Generating caption...")
    feature = extract_features(image, resnet_model)
    caption = generate_caption(model, tokenizer, feature, max_length)
    
    st.success(f"📝 **Generated Caption:** {caption}")
    
    # ---- Translate and Speak ----
    translator = Translator()
    languages = {
        "English": "en",
        "Hindi": "hi",
        "Malayalam": "ml",
        "French": "fr",
        "Spanish": "es"
    }

    st.write("### 🌐 Translations & Audio")
    for lang_name, lang_code in languages.items():
        if lang_code != "en":
            translated = translator.translate(caption, dest=lang_code).text
        else:
            translated = caption
        
        st.write(f"**{lang_name}:** {translated}")
        
        # Save TTS audio temporarily
        tts = gTTS(text=translated, lang=lang_code)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
            tts.save(tmpfile.name)
            st.audio(tmpfile.name, format="audio/mp3")
