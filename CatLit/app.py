import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import torch
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer, BertForSequenceClassification
from torchvision import transforms, models

# ====================== CONFIG ======================
st.set_page_config(
    page_title="Multi-Model Tester",
    page_icon="rocket",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Paths
TABULAR_MODEL_PATH = "src/modul6/model/tabular_model.pkl"
TEXT_MODEL_PATH    = "src/modul6/model/text_model.pkl"
IMAGE_MODEL_PATH   = "src/modul6/model/image_model.pkl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====================== CUSTOM CSS ======================
st.markdown("""
<style>
    .big-font {font-size: 22px !important; font-weight: bold;}
    .success-box {padding: 1rem; border-radius: 10px; background: #f0fff4; border-left: 5px solid #00d4aa;}
    .metric-card {background: #f9f9f9; padding: 1rem; border-radius: 10px; text-align: center;}
    .confidence-high {color: #00d4aa;}
    .confidence-med {color: #ffa500;}
    .confidence-low {color: #ff4757;}
</style>
""", unsafe_allow_html=True)

# ====================== LOAD MODELS ======================
@st.cache_resource(show_spinner="Memuat model Tabular...")
def load_tabular_model():
    if not os.path.exists(TABULAR_MODEL_PATH):
        st.warning(f"Model tabular tidak ditemukan di: {TABULAR_MODEL_PATH}")
        return None
    return joblib.load(TABULAR_MODEL_PATH)

@st.cache_resource(show_spinner="Memuat model BERT (Text)...")
def load_text_model():
    if not os.path.exists(TEXT_MODEL_PATH):
        st.warning(f"Model teks tidak ditemukan di: {TEXT_MODEL_PATH}")
        return None, None, None
    with open(TEXT_MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    tokenizer = bundle["tokenizer"]
    encoder = bundle["encoder"]
    num_labels = bundle["num_labels"]

    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=num_labels)
    model.load_state_dict(bundle["model_state_dict"])
    model.to(device) # pyright: ignore[reportArgumentType]
    model.eval()
    return model, tokenizer, encoder

@st.cache_resource(show_spinner="Memuat model ResNet (Image)...")
def load_image_model():
    if not os.path.exists(IMAGE_MODEL_PATH):
        st.warning(f"Model gambar tidak ditemukan di: {IMAGE_MODEL_PATH}")
        return None, None
    with open(IMAGE_MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    class_names = bundle["class_names"]
    num_classes = len(class_names)

    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names

# Load semua model saat app mulai
with st.spinner("Sedang memuat semua model... (bisa agak lama di pertama kali)"):
    tabular_pkg = load_tabular_model()
    text_model, text_tokenizer, text_encoder = load_text_model()
    image_model, image_classes = load_image_model()

# ====================== PREDICTION FUNCTIONS ======================
def predict_tabular_with_confidence(input_data, package):
    model = package["model"]
    scaler = package["scaler"]
    encoders = package["encoders"]
    columns = package["columns"]

    df = pd.DataFrame([input_data])
    for col, enc in encoders.items():
        df[col] = df[col].apply(lambda x: enc.transform([x])[0] if x in enc.classes_ else -1)
    num_cols = [c for c in columns if c not in encoders]
    df[num_cols] = scaler.transform(df[num_cols])

    probas = model.predict_proba(df[columns])[0]
    pred_idx = np.argmax(probas)
    pred_class = model.predict(df[columns])[0]
    confidence = probas[pred_idx] * 100

    return ("Income >50K" if pred_class == 1 else "Income <=50K"), confidence, probas

def predict_text_with_confidence(text, model, tokenizer, encoder):
    MAX_LEN = 28
    encoding = tokenizer([text], truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        confidence, pred_idx = torch.max(probs, dim=0)
        pred_label = encoder.inverse_transform([pred_idx.cpu().item()])[0]
        confidence_pct = confidence.item() * 100
        prob_dict = {k: v.item()*100 for k, v in zip(encoder.classes_, probs.cpu())}
    return pred_label, confidence_pct, prob_dict

def predict_image_with_confidence(image, model, class_names):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, pred_idx = torch.max(probs, dim=0)
        pred_label = class_names[pred_idx.item()]
        confidence_pct = confidence.item() * 100
        prob_dict = {name: round(p.item()*100, 2) for name, p in zip(class_names, probs.cpu())}
    return pred_label, confidence_pct, prob_dict

# ====================== SIDEBAR ======================
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <img src="https://avatars.githubusercontent.com/u/148778854?s=400&u=2a442d775e2fa43d75b98fb889bd3f2bf9432872&v=4" 
             width="160" 
             style="border-radius: 50%; border: 4px solid #FF6B6B; box-shadow: 0 8px 20px rgba(255,107,107,0.3);">
        <h2 style="margin: 20px 0 8px 0; color: #FF6B6B; font-size: 28px;">NekoML</h2>
        <p style="color: #999; font-size: 16px; margin-bottom: 25px;">Multi-Model Playground</p>
    </div>
    <hr style="border-color: #444; margin: 25px 0;">
    """, unsafe_allow_html=True)

    # Status model
    st.markdown("### Status Model")
    
    if tabular_pkg:
        st.markdown("**Tabular (RF)** → Ready")
    else:
        st.markdown("**Tabular (RF)** → Not Loaded")
        
    if text_model:
        st.markdown("**Text (BERT)** → Ready")
    else:
        st.markdown("**Text (BERT)** → Not Loaded")
        
    if image_model:
        st.markdown("**Image (ResNet)** → Ready")
    else:
        st.markdown("**Image (ResNet)** → Not Loaded")

    st.markdown("---")
    
    st.markdown("""
    <div style="text-align: center; color: #888; font-size: 14px;">
        <p>Dibuat dengan penuh kasih sayang(>///<)</p>
        <p><strong>Rofiq Samanhudi</strong><br>
        260 • Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)


# ====================== HEADER UTAMA (JADI LEBIH EPIC!) ======================
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #FF6B6B, #FF8E53);
        border-radius: 15px;
        margin: -webkit-box-shadow: 0 10px 30px rgba(255,107,107,0.3);
        box-shadow: 0 10px 30px rgba(255,107,107,0.3);
        margin-bottom: 2rem;
        color: white;
    }
    .subtitle {
        font-size: 1.4rem;
        margin-top: 10px;
        opacity: 0.95;
    }
</style>

<div class="main-header">
    <h1>Multi-Model Inference</h1>
    <p class="subtitle">Tabular • Text • Image</p>
</div>
""", unsafe_allow_html=True)

# Tabs dengan emoji biar lebih hidup
tab1, tab2, tab3 = st.tabs([
    "Income Prediction (Tabular)", 
    "Sentiment Analysis (Text)", 
    "Image Classification"
])

# ====================== TAB 1: TABULAR ======================
with tab1:
    st.header("Prediksi Penghasilan >$50K (Adult Census Dataset)")
    
    if not tabular_pkg:
        st.error("Model tabular tidak tersedia.")
    else:
        col1, col2 = st.columns(2)
        input_dict = {}

        # Example data
        default_values = {
            "age": 39, "fnlwgt": 77516, "educational-num": 13,
            "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40
        }

        # Numerical
        for i, col in enumerate(default_values):
            with [col1, col2][i % 2]:
                input_dict[col] = st.number_input(
                    col.replace("-", " ").title(),
                    value=default_values[col],
                    step=1,
                    help=f"Default: {default_values[col]}"
                )

        # Categorical
        st.markdown("#### Data Kategorikal")
        cat_cols = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "gender", "native-country"]
        for i, col in enumerate(cat_cols):
            if col in tabular_pkg["encoders"]:
                with st.expander(f"{col.replace('-', ' ').title()}", expanded=False):
                    input_dict[col] = st.selectbox(
                        "Pilih nilai:", 
                        options=tabular_pkg["encoders"][col].classes_,
                        index=0,
                        key=f"cat_{col}"
                    )

        if st.button("Predict Income", type="primary", use_container_width=True):
            with st.spinner("Sedang memprediksi..."):
                label, conf, probas = predict_tabular_with_confidence(input_dict, tabular_pkg)
                
            st.markdown(f"<div class='success-box'>Prediction: <span class='big-font'>{label}</span></div>", unsafe_allow_html=True)
            
            # Confidence color
            conf_color = "confidence-high" if conf >= 80 else "confidence-med" if conf >= 60 else "confidence-low"
            st.markdown(f"<h2 class='{conf_color}' style='text-align:center;'>Confidence: {conf:.2f}%</h2>", unsafe_allow_html=True)
            
            chart_df = pd.DataFrame({
                "Kelas": ["<=50K", ">50K"],
                "Probabilitas (%)": [probas[0]*100, probas[1]*100]
            })
            st.bar_chart(chart_df.set_index("Kelas"), height=300, use_container_width=True)

# ====================== TAB 2: TEXT ======================
with tab2:
    st.header("Analisis Sentimen dengan BERT")
    
    if not text_model:
        st.error("Model BERT belum berhasil dimuat.")
        st.stop()

    # Contoh teks
    example_texts = {
        "Positive": "Pretty good, entertaining, and worth watching.",
        "Neutral": "It was just okay, not bad but not great either.",
        "Negative": "Boring, slow plot, stiff acting.",
    }

    col1, col2 = st.columns([3, 1])

    with col1:
        # Kita pakai st.session_state sebagai sumber kebenaran utama
        if "review_text" not in st.session_state:
            st.session_state.review_text = ""

        user_text = st.text_area(
            "Masukkan teks review:",
            value=st.session_state.review_text,   # ← ini kuncinya!
            height=140,
            placeholder="Ketik review di sini atau pilih contoh di sebelah →",
            key="text_area_main"  # tetap pakai key biar aman
        )

        # Update session state setiap kali user ngetik manual
        st.session_state.review_text = user_text

    with col2:
        st.markdown("**Contoh Cepat:**")
        for label, text in example_texts.items():
            if st.button(label, use_container_width=True):
                st.session_state.review_text = text
                st.rerun()  # refresh biar langsung muncul

    # Tombol prediksi
    if st.button("Analisis Sentimen", type="primary", use_container_width=True):
        if not st.session_state.review_text.strip():
            st.warning("Tolong masukkan atau pilih teks terlebih dahulu ya!")
        else:
            with st.spinner("BERT sedang membaca perasaan teks..."):
                pred, conf, prob_dict = predict_text_with_confidence(
                    st.session_state.review_text, text_model, text_tokenizer, text_encoder
                )

            # Hasil cantik
            st.success(f"**Sentimen: {pred.upper()}**")

            # Progress bar berwarna sesuai sentimen
            progress_bar = st.progress(0)
            if "pos" in pred.lower():
                st.success(f"Confidence: {conf:.2f}%")
                progress_bar.progress(conf / 100)
            elif "neg" in pred.lower():
                st.error(f"Confidence: {conf:.2f}%")
                progress_bar.progress(conf / 100)
            else:
                st.info(f"Confidence: {conf:.2f}%")
                progress_bar.progress(conf / 100)

            # Chart + tabel
            prob_df = pd.DataFrame([
                {"Sentimen": k, "Probabilitas (%)": round(v, 2)} 
                for k, v in prob_dict.items()
            ]).sort_values("Probabilitas (%)", ascending=False)

            st.bar_chart(prob_df.set_index("Sentimen"), use_container_width=True)
            
            with st.expander("Detail semua probabilitas"):
                st.dataframe(prob_df.style.background_gradient(cmap="viridis"), use_container_width=True)

# ====================== TAB 3: IMAGE ======================
with tab3:
    st.header("Klasifikasi Gambar dengan ResNet18")
    
    if not image_model:
        st.error("Model gambar tidak tersedia.")
    else:
        uploaded = st.file_uploader("Upload gambar (JPG/PNG)", type=["jpg", "jpeg", "png"], help="Max 10MB")
        
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Gambar yang diupload", use_column_width=True)
            
            if st.button("Klasifikasi Gambar", type="primary", use_container_width=True):
                with st.spinner("ResNet sedang menganalisis gambar..."):
                    pred, conf, prob_dict = predict_image_with_confidence(img, image_model, image_classes)
                
                st.success(f"**Predicted: {pred}**")
                
                # Confidence meter
                if conf >= 90:
                    st.success(f"Confidence: {conf:.2f}% (Sangat Yakin!)")
                elif conf >= 70:
                    st.info(f"Confidence: {conf:.2f}% (Cukup Yakin)")
                else:
                    st.warning(f"Confidence: {conf:.2f}% (Kurang Yakin)")
                
                # Top 5 prediksi
                sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:5]
                top5_df = pd.DataFrame(sorted_probs, columns=["Kelas", "Confidence (%)"])
                st.table(top5_df)

st.markdown("---")
st.caption("Multi-Model Testing App • Tabular (RF) • Text (BERT) • Image (ResNet) • Built with Streamlit")
