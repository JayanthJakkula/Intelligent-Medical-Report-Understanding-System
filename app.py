import os
import json
import numpy as np
import pandas as pd
import torch
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import math

# Import custom modules
from src.models import BaselineModel
from src.explainability import ClinicalExplainer, clean_text
from src.pdf_generator import PDFReportGenerator

# Set up paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Set page config
st.set_page_config(
    page_title="Intelligent Medical Report Understanding System",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        color: #F8FAFC;
    }
    
    /* Main Background */
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
    }
    
    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(6, 182, 212, 0.4);
    }
    
    /* Metric styling */
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 32px;
        font-weight: 700;
        color: #06B6D4;
        text-shadow: 0 0 10px rgba(6, 182, 212, 0.3);
    }
    .metric-label {
        font-size: 14px;
        color: #94A3B8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Animated Pulse */
    .pulse-dot {
        height: 10px;
        width: 10px;
        background-color: #10B981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #10B981;
        animation: pulse 1.8s infinite;
        margin-right: 8px;
    }
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    
    /* Custom attention text highlighting */
    .attention-box {
        background-color: rgba(15, 23, 42, 0.6);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 20px;
        line-height: 2.2;
        font-size: 16px;
        color: #E2E8F0;
    }
    .attention-word {
        padding: 2px 6px;
        margin: 2px;
        border-radius: 4px;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        display: inline-block;
        cursor: pointer;
    }
    .attention-word:hover {
        transform: scale(1.1);
        z-index: 10;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }
    
    /* Customize Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] li, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] h4, 
    [data-testid="stSidebar"] h5, 
    [data-testid="stSidebar"] h6 {
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] > div {
        color: #94A3B8 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] > div {
        color: #06B6D4 !important;
    }
</style>
""", unsafe_allow_html=True)

# Cache Explainer Initialization
@st.cache_resource
def get_explainer():
    return ClinicalExplainer()

# Cache Baseline Model Initialization
@st.cache_resource
def get_baseline_model(vocab_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BaselineModel(vocab_size=vocab_size, embed_dim=128, hidden_dim=64, num_classes=5).to(device)
    model_path = os.path.join('data', 'baseline_model.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device

# Sample Reports
SAMPLES = {
    "Select a Sample Report...": "",
    "Cardiology - Coronary Artery Disease": "The patient is a 58-year-old male who presents with a history of progressive shortness of breath and exertional chest pain. He underwent a coronary angiogram which revealed significant two-vessel coronary artery disease with 90% occlusion in the left anterior descending artery. Electrocardiogram shows sinus rhythm with left ventricular hypertrophy. He is scheduled for a coronary artery bypass graft surgery.",
    "Neurology - Brain MRI Scan": "The patient is a 45-year-old female presenting with a sudden onset of a severe headache, described as the worst headache of her life, accompanied by mild neck stiffness and photophobia. She denies any prior history of similar headaches. Neurological examination reveals she is alert and oriented, cranial nerves are intact, but there is mild pronator drift on the right side. A brain MRI scan was ordered to rule out a subarachnoid hemorrhage or aneurysm.",
    "Orthopedics - Knee Ligament Tear": "A 24-year-old active male presents with acute pain and swelling in his left knee after twisting it during a soccer match yesterday. He heard a loud pop at the time of injury and was unable to bear weight. Physical examination reveals a positive Lachman test and anterior drawer test, suggesting an anterior cruciate ligament tear. An MRI of the left knee is scheduled to evaluate for associated meniscus tears.",
    "Radiology - Chest Radiograph": "EXAMINATION: Chest radiograph, two views. INDICATIONS: Cough and fever. FINDINGS: The lungs are clear. There is no focal consolidation, pleural effusion, or pneumothorax. The cardiomediastinal contour is normal. The osseous structures are intact. IMPRESSION: No acute cardiopulmonary disease.",
    "Dermatology - Malignant Melanoma Screening": "The patient is a 36-year-old female presenting with a changing mole on her back. The lesion has been present for several years but has recently darkened and become asymmetrical. Physical examination reveals a 6 mm hyperpigmented macule with irregular borders and color variegation. A punch biopsy of the lesion was performed and sent to pathology to rule out malignant melanoma."
}

# Generate Sinusoidal Positional Encoding from scratch
def get_positional_encoding_matrix(max_len, d_model):
    pe = np.zeros((max_len, d_model))
    for pos in range(max_len):
        for i in range(0, d_model, 2):
            div_term = math.exp(i * -(math.log(10000.0) / d_model))
            pe[pos, i] = math.sin(pos * div_term)
            if i + 1 < d_model:
                pe[pos, i + 1] = math.cos(pos * div_term)
    return pe

def run_baseline_inference(raw_text, baseline_model, vocab, class_mapping, device):
    cleaned = clean_text(raw_text)
    words = cleaned.split()
    if len(words) == 0:
        return None
        
    ids = [vocab.get(w, vocab.get("<UNK>", 1)) for w in words]
    max_len = 256
    
    if len(ids) < max_len:
        ids = ids + [vocab.get("<PAD>", 0)] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
        
    ids_tensor = torch.tensor([ids], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits = baseline_model(ids_tensor)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        
    idx_to_class = {int(k): v for k, v in class_mapping['idx_to_class'].items()}
    return {idx_to_class[i]: float(probs[i]) for i in range(len(idx_to_class))}

# Streamlit UI Construction
def main():
    # Sidebar stats
    st.sidebar.markdown("<h2 style='text-align: center;'>⚕️ System Status</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    st.sidebar.markdown(
        """
        <div style='display: flex; align-items: center; justify-content: center; margin-bottom: 20px;'>
            <span class='pulse-dot'></span>
            <span style='color: #10B981; font-weight: 600;'>NLP Engines Active</span>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Vocabulary & Dataset Details
    vocab_size = 10677
    try:
        with open(os.path.join('data', 'vocab.json'), 'r') as f:
            v_data = json.load(f)
            vocab_size = len(v_data['vocab'])
    except:
        pass
        
    st.sidebar.markdown("### Vocabulary Metrics")
    st.sidebar.metric(label="Medical Vocabulary Size", value=f"{vocab_size:,} words")
    st.sidebar.metric(label="Minimum Token Frequency", value="2")
    
    st.sidebar.markdown("### Specialty Map")
    st.sidebar.markdown(
        """
        *   **Cardiology** (Cardiovascular / Pulmonary)
        *   **Neurology** (Neurology)
        *   **Orthopedics** (Orthopedic)
        *   **Radiology** (Radiology)
        *   **Dermatology** (Dermatology)
        """
    )
    
    # Explainer Init
    try:
        explainer = get_explainer()
        baseline_model, device = get_baseline_model(len(explainer.vocab))
    except Exception as e:
        st.error(f"Error loading models. Have you run 'src/train.py'? Exception: {e}")
        return

    # Header Title
    st.markdown("<h1 style='text-align: center; font-size: 3rem; margin-bottom: 10px;'>⚕️ Intelligent Medical Report Understanding System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94A3B8; font-size: 1.1rem; margin-bottom: 40px;'>Clinical NLP & Self-Attention Explainability Suite</p>", unsafe_allow_html=True)
    
    # Left Input / Right Analysis layout
    col_input, col_results = st.columns([2, 3])
    
    with col_input:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("📝 Input Medical Report")
        
        # Sample selection
        selected_sample = st.selectbox(
            "Quick Load Sample Transcription:",
            options=list(SAMPLES.keys())
        )
        
        default_text = SAMPLES[selected_sample] if selected_sample else ""
        
        # Text input area
        raw_text = st.text_area(
            "Paste Doctor's Transcription Report Here:",
            value=default_text,
            height=300,
            placeholder="Type or paste medical notes..."
        )
        
        # File uploader
        uploaded_file = st.file_uploader("Or upload clinical text file (.txt):", type=["txt"])
        if uploaded_file is not None:
            raw_text = uploaded_file.read().decode("utf-8")
            
        analyze_button = st.button("🔍 Run Explainable Analysis", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_results:
        if analyze_button and raw_text.strip():
            with st.spinner("Executing NLP Pipeline & Extracting Attention Gradients..."):
                # Run Attention-Based Explainer
                results = explainer.analyze_report(raw_text)
                
                if results:
                    # Run Baseline Inference
                    with open(os.path.join('data', 'class_mapping.json'), 'r') as f:
                        class_mapping = json.load(f)
                    baseline_probs = run_baseline_inference(
                        raw_text, baseline_model, explainer.vocab, class_mapping, device
                    )
                    
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("📊 Diagnostic Predictions")
                    
                    # Specialty & Confidence Layout
                    m_col1, m_col2 = st.columns(2)
                    with m_col1:
                        st.markdown(f"<div class='metric-label'>Predicted Specialty</div>", unsafe_allow_html=True)
                        st.markdown(f"<div class='metric-value'>🩺 {results['predicted_specialty']}</div>", unsafe_allow_html=True)
                    with m_col2:
                        st.markdown(f"<div class='metric-label'>Self-Attention Confidence</div>", unsafe_allow_html=True)
                        st.markdown(f"<div class='metric-value'>⚡ {results['confidence']*100:.2f}%</div>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Model Comparison Chart
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("⚖️ Model Prediction Probabilities")
                    
                    df_probs = []
                    for k, v in results['probabilities'].items():
                        df_probs.append({'Specialty': k, 'Probability': v, 'Model': 'Self-Attention'})
                    if baseline_probs:
                        for k, v in baseline_probs.items():
                            df_probs.append({'Specialty': k, 'Probability': v, 'Model': 'Baseline (Dense)'})
                            
                    df_probs = pd.DataFrame(df_probs)
                    
                    fig_probs = px.bar(
                        df_probs,
                        x='Probability',
                        y='Specialty',
                        color='Model',
                        barmode='group',
                        orientation='h',
                        color_discrete_map={'Self-Attention': '#06B6D4', 'Baseline (Dense)': '#3B82F6'},
                        template='plotly_dark'
                    )
                    fig_probs.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        height=250,
                        margin=dict(l=0, r=0, t=10, b=0)
                    )
                    st.plotly_chart(fig_probs, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Attention Map highlighting (Interactive HTML)
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("🗺️ Clinical Attention Map")
                    st.write("Words are highlighted according to the Self-Attention weight distribution. Hovering over a word displays its exact attribution score.")
                    
                    word_an = results['word_analysis']
                    html_elements = []
                    
                    for item in word_an:
                        word = item['word']
                        importance = item['importance']
                        # Set opacity based on importance (using a red highlight)
                        opacity = max(0.02, min(importance * 0.7, 0.75)) # clamp opacity
                        color = f"rgba(239, 68, 68, {opacity})"
                        
                        tooltip = f"Combined Attribution: {importance:.3f}\\nAttention Weight: {item['norm_attention']:.3f}\\nSaliency Gradient: {item['norm_saliency']:.3f}"
                        
                        html_elements.append(
                            f"<span class='attention-word' style='background-color: {color};' title='{tooltip}'>{word}</span>"
                        )
                        
                    highlighted_text = " ".join(html_elements)
                    st.markdown(
                        f"<div class='attention-box'>{highlighted_text}</div>",
                        unsafe_allow_html=True
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Diagnostic Importance Bar Chart
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("🔑 Key Diagnostic Terms (Attribution)")
                    
                    top_words_df = pd.DataFrame(results['top_diagnostic_words'][:10])
                    if not top_words_df.empty:
                        fig_imp = px.bar(
                            top_words_df,
                            x='importance',
                            y='word',
                            orientation='h',
                            color='importance',
                            color_continuous_scale='Bluered',
                            template='plotly_dark',
                            labels={'importance': 'Combined Attribution', 'word': 'Clinical Term'}
                        )
                        fig_imp.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            height=300,
                            margin=dict(l=0, r=0, t=10, b=0)
                        )
                        st.plotly_chart(fig_imp, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Positional Encodings
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("📐 Sinusoidal Positional Encoding Heatmaps (Task 5)")
                    st.write("Visualizing order encoding via sinusoidal frequencies across embedding dimensions from scratch.")
                    
                    # Generate PE matrices
                    d_model = 128
                    
                    # Token position inside sentence heatmap (e.g. 50 positions)
                    token_pe = get_positional_encoding_matrix(50, d_model)
                    # Sentence position inside document heatmap (e.g. 20 positions)
                    sentence_pe = get_positional_encoding_matrix(20, d_model)
                    
                    pe_col1, pe_col2 = st.columns(2)
                    
                    with pe_col1:
                        st.write("##### Token Position Encoding (Pos: 0 - 50)")
                        fig_tok_pe = go.Figure(data=go.Heatmap(
                            z=token_pe,
                            colorscale='Viridis',
                            colorbar=dict(title="PE Value", len=0.7)
                        ))
                        fig_tok_pe.update_layout(
                            xaxis_title="Embedding Dimension Index",
                            yaxis_title="Token Position inside Sentence",
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            height=300,
                            margin=dict(l=0, r=0, t=10, b=0)
                        )
                        st.plotly_chart(fig_tok_pe, use_container_width=True)
                        
                    with pe_col2:
                        st.write("##### Sentence Position Encoding (Pos: 0 - 20)")
                        fig_sent_pe = go.Figure(data=go.Heatmap(
                            z=sentence_pe,
                            colorscale='Plasma',
                            colorbar=dict(title="PE Value", len=0.7)
                        ))
                        fig_sent_pe.update_layout(
                            xaxis_title="Embedding Dimension Index",
                            yaxis_title="Sentence Position inside Document",
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            height=300,
                            margin=dict(l=0, r=0, t=10, b=0)
                        )
                        st.plotly_chart(fig_sent_pe, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # PDF Report Download (Bonus)
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.subheader("📄 Clinical PDF Report Generation")
                    st.write("Compile all clinical predictions, confidence scores, and diagnostic attributions into a formatted PDF document.")
                    
                    pdf_path = os.path.join(DATA_DIR, "clinical_analysis_report.pdf")
                    
                    # Generate PDF on click
                    try:
                        PDFReportGenerator.generate_report(pdf_path, raw_text, results)
                        with open(pdf_path, "rb") as f:
                            pdf_bytes = f.read()
                            
                        st.download_button(
                            label="📥 Download Clinical PDF Analysis Report",
                            data=pdf_bytes,
                            file_name="clinical_analysis_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error compiling PDF report: {e}")
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                else:
                    st.error("Report text is empty or invalid. Please check your inputs.")
        else:
            # Welcome banner when no report is analyzed
            st.info("👈 Enter a medical report transcription on the left and click 'Run Explainable Analysis' to begin clinical interpretation.")

if __name__ == '__main__':
    main()
