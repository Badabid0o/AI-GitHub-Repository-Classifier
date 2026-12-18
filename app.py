import streamlit as st
import pandas as pd
import re
import torch
import base64
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. Page configuration and CSS designs (background and effects)
# ==========================================
st.set_page_config(page_title="GitHub Classification AI", layout="centered")

# Function to read image and convert to Base64 for use in CSS
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Name of the uploaded file
main_bg_ext = "background/github-nedir-ne-ise-yarar-1.jpg"

try:
    bin_str = get_base64_of_bin_file(main_bg_ext)

    # Custom CSS designs:
    # 1. Fixed background covering the page with a dark overlay
    # 2. Glassmorphism design for main container and elements
    # 3. Improved fonts and button styling
    page_bg_img = f'''
    <style>
    /* Main background styling and opacity layer */
    .stApp {{
        background-image: linear-gradient(rgba(10, 15, 30, 0.85), rgba(10, 15, 30, 0.95)),
                          url("data:image/jpg;base64,{bin_str}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    /* Make Streamlit header transparent */
    header[data-testid="stHeader"] {{
        background: rgba(0,0,0,0);
    }}

    /* Main container styling (glassmorphism effect) */
    .block-container {{
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 3rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-top: 2rem;
        margin-bottom: 2rem;
    }}

    /* Improve headings and text styling */
    h1, h2, h3, p {{
        color: #f0f6fc !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }}

    .stMarkdown p {{
        color: #c9d1d9 !important;
    }}

    /* Style input fields to match glassmorphism design */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {{
        background-color: rgba(0, 0, 0, 0.2) !important;
        color: #f0f6fc !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }}

    .stTextInput label, .stTextArea label {{
        color: #8b949e !important;
        font-weight: bold;
    }}

    /* Aesthetic effects for prediction button */
    div.stButton > button:first-child {{
        background: linear-gradient(45deg, #238636, #2ea043);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 10px;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(46, 160, 67, 0.4);
        transition: all 0.3s ease;
    }}

    div.stButton > button:first-child:hover {{
        background: linear-gradient(45deg, #2ea043, #3fb950);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(46, 160, 67, 0.6);
    }}

    /* Style success alert box (Result) */
    div[data-testid="stAlert"] {{
        background-color: rgba(35, 134, 54, 0.2) !important;
        border: 1px solid rgba(56, 239, 125, 0.3) !important;
        border-radius: 10px;
        color: #f0f6fc !important;
    }}

    div[data-testid="stMetric"] {{
        background-color: rgba(255, 255, 255, 0.03);
        padding: 10px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }}
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)
except FileNotFoundError:
    st.warning(f"⚠️ Image file `{main_bg_ext}` not found. App will run with default background.")
    st.title("🚀 GitHub Repository Classification")


# --- Rest of the code (logic) unchanged ---

st.markdown("<h1 style='text-align: center;'>AI GitHub Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.1em;'>Enter repository data below, and the trained BERT model will predict the most suitable classification.</p>", unsafe_allow_html=True)
st.markdown("---")

# ==========================================
# 2. Loading and processing functions (Cache)
# ==========================================
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("github_final_dataset.csv")

    def extract_label(query):
        match = re.search(r'topic:([\w-]+)', str(query))
        return match.group(1) if match else 'unknown'

    df['label'] = df['search_query'].apply(extract_label)
    return df

@st.cache_resource
def load_model():
    model_path = "bert_github_classifier"
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertForSequenceClassification.from_pretrained(model_path)
        model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as e:
        return None, None, None

def clean_text(text):
    if not isinstance(text, str): return ''
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    text = re.sub(r'#{1,6}\s?', '', text)
    text = re.sub(r'[`*_~|>]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Load data and model in the background
with st.spinner('Loading model and data...'):
    df = load_and_clean_data()
    le = LabelEncoder()
    le.fit(df['label'])
    tokenizer, model, device = load_model()

# ==========================================
# 3. Prediction Interface
# ==========================================
if model is None:
    st.error("⚠️ Model folder `bert_github_classifier` not found. Please verify the model path.")
else:
    # Input fields
    col1, col2 = st.columns(2)
    with col1:
        repo_name = st.text_input("Repository Name (Optional):", placeholder="e.g., tensorflow")
    with col2:
        language = st.text_input("Programming Language (Optional):", placeholder="e.g., Python")

    desc_input = st.text_area("Repository Description:", height=100, placeholder="Enter a brief project description here...")
    readme_input = st.text_area("README Content:", height=200, placeholder="Paste a portion of the README file here for higher accuracy...")

    st.markdown("<br>", unsafe_allow_html=True) # Add spacing

    # Prediction button
    if st.button("Predict Classification 🪄", type="primary", use_container_width=True):
        if not desc_input and not readme_input:
            st.warning("Please enter at least the Description or README.")
        else:
            with st.spinner("🧠 Model is analyzing text, please wait a moment..."):
                # Prepare text in the same format as training
                metadata_parts = []
                if repo_name: metadata_parts.append(f'repository name: {clean_text(repo_name)}')
                if language: metadata_parts.append(f'language: {clean_text(language)}')

                body_parts = []
                if desc_input: body_parts.append(f'description: {clean_text(desc_input)}')
                if readme_input: body_parts.append(f'readme: {clean_text(readme_input)[:1200]}')

                metadata = ' . '.join(metadata_parts)
                body = ' . '.join(body_parts)
                input_text = f'{metadata} [SEP] {body}' if metadata and body else metadata or body

                # Make prediction
                inputs = tokenizer(input_text, padding='max_length', truncation=True, max_length=256, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_class_id = torch.argmax(logits, dim=1).item()
                    confidence = torch.softmax(logits, dim=1).max().item() * 100

                predicted_label = le.inverse_transform([predicted_class_id])[0]

                # Display result with formatting
                st.markdown("---")
                st.markdown(f"<h3 style='text-align: center; color: #38ef7d !important;'>Predicted Classification:</h3>", unsafe_allow_html=True)
                st.success(f"### **{predicted_label}**")
                st.metric(label="Confidence Score", value=f"{confidence:.2f}%")