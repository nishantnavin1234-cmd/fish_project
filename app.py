import streamlit as st
from PIL import Image
import torch
import json
import torchvision.models as models
import torch.nn as nn
from torchvision import transforms
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Fish Species Classifier",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #0066cc;
        --secondary-color: #00a8e8;
        --accent-color: #00d9ff;
        --success-color: #06a77d;
        --warning-color: #f77f00;
        --background-color: #f0f8ff;
    }
    
    /* Header styling */
    .main-header {
        font-size: 3em;
        font-weight: 700;
        background: linear-gradient(135deg, #0066cc 0%, #00a8e8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 10px;
    }
    
    .sub-header {
        font-size: 1.2em;
        color: #555;
        margin-bottom: 30px;
        font-weight: 500;
    }
    
    /* Card styling */
    .prediction-card {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 100%);
        border-left: 5px solid #0066cc;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 20px 0;
    }
    
    .info-card {
        background: linear-gradient(135deg, #f0f8ff 0%, #e6f2ff 100%);
        border-left: 5px solid #00a8e8;
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
    }
    
    /* Prediction result styling */
    .fish-name {
        font-size: 2.2em;
        font-weight: 700;
        color: #0066cc;
        margin: 10px 0;
    }
    
    .confidence-label {
        font-size: 1.1em;
        color: #666;
        font-weight: 600;
        margin-top: 15px;
    }
    
    .confidence-value {
        font-size: 1.8em;
        color: #06a77d;
        font-weight: 700;
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #0066cc 0%, #00a8e8 100%);
        border-radius: 10px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #0066cc 0%, #00a8e8 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 30px;
        font-size: 1em;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 8px rgba(0, 102, 204, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 102, 204, 0.4);
    }
    
    /* File uploader styling */
    .uploadedFile {
        background: linear-gradient(135deg, #f0f8ff 0%, #e6f2ff 100%);
        border: 2px dashed #0066cc;
        border-radius: 10px;
        padding: 20px;
    }
    
    /* Sidebar styling */
    .sidebar-section {
        background: linear-gradient(135deg, #f0f8ff 0%, #e6f2ff 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    
    /* Metric styling */
    .metric-container {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 100%);
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    .metric-label {
        color: #666;
        font-size: 0.9em;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    
    .metric-value {
        font-size: 1.8em;
        font-weight: 700;
        background: linear-gradient(135deg, #0066cc 0%, #00a8e8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
</style>
""", unsafe_allow_html=True)

# Load classes
with open("model/fish_classes.json", "r") as f:
    classes = json.load(f)

# Load fish descriptions
with open("model/fish_descriptions.json", "r") as f:
    fish_descriptions = json.load(f)

# Load model
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(1024, len(classes))
model.load_state_dict(torch.load("model/fish_classifier.pth", map_location="cpu"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# Sidebar
with st.sidebar:
    st.markdown("### 📊 About This App")
    st.info("""
    **Fish Species Classifier** is an AI-powered tool that identifies fish species 
    from images using deep learning (MobileNetV3).
    
    **Features:**
    - 🎯 Instant species identification
    - 📈 Confidence scoring
    - 🔝 Top 5 predictions
    - 📝 Species information
    """)
    
    st.markdown("### ⚙️ How to Use")
    st.markdown("""
    1. Upload a fish image (JPG, PNG, or JPEG)
    2. Choose display options
    3. View predictions with confidence scores
    4. Explore top predictions
    """)
    
    # Settings
    st.markdown("### 🎨 Preferences")
    show_top_5 = st.checkbox("Show Top 5 Predictions", value=True)
    show_detailed_info = st.checkbox("Show Detailed Info", value=True)

# Main content
st.markdown('<p class="main-header">🐟 Fish Species Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Marine Species Identification</p>', unsafe_allow_html=True)

# Create two columns for layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Choose a fish image", type=["jpg","png","jpeg"], label_visibility="collapsed")

with col2:
    st.markdown("### ℹ️ Instructions")
    st.markdown("""
    - Upload a clear image of a fish
    - The model works best with well-lit images
    - Supports JPG, PNG, and JPEG formats
    """)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Display image and predictions side by side
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("### 🖼️ Uploaded Image")
        st.image(image, use_column_width=True, caption="Your uploaded fish image")
    
    with col2:
        st.markdown("### 🔍 Processing...")
        
        # Process image
        img = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(img)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            top_probs, top_classes = torch.topk(probs, k=min(5, len(classes)), dim=1)
        
        # Main prediction card
        top_prediction = classes[top_classes[0, 0].item()]
        top_confidence = top_probs[0, 0].item()
        
        st.markdown(f"""
        <div class="prediction-card">
            <div class="fish-name">{top_prediction}</div>
            <div class="confidence-label">Confidence Score</div>
            <div class="confidence-value">{top_confidence*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence progress bar
        st.progress(top_confidence, text=f"Confidence: {top_confidence*100:.2f}%")
    
    # Top predictions section
    if show_top_5:
        st.markdown("---")
        st.markdown("### 🏆 Top 5 Predictions")
        
        # Create columns for top 5
        prediction_cols = st.columns(5)
        
        for idx, (col, prob, class_idx) in enumerate(zip(prediction_cols, top_probs[0], top_classes[0])):
            fish_name = classes[class_idx.item()]
            confidence = prob.item()
            
            with col:
                st.markdown(f"""
                <div class="metric-container">
                    <div style="font-size: 2em; margin-bottom: 10px;">#{idx+1}</div>
                    <div class="metric-label">{fish_name}</div>
                    <div class="metric-value">{confidence*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
    
    # Detailed predictions list
    st.markdown("---")
    st.markdown("### 📋 All Predictions")
    
    all_probs, all_classes = torch.topk(probs, k=len(classes), dim=1)
    
    prediction_data = []
    for prob, class_idx in zip(all_probs[0], all_classes[0]):
        fish_name = classes[class_idx.item()]
        confidence = prob.item()
        prediction_data.append({
            "Fish Species": fish_name,
            "Confidence": f"{confidence*100:.2f}%",
            "Score": confidence
        })
    
    # Display as dataframe with custom styling
    st.dataframe(
        prediction_data,
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0,
                max_value=1,
            ),
        },
        hide_index=True,
        use_container_width=True
    )
    
    # Additional details
    if show_detailed_info:
        st.markdown("---")
        st.markdown("### 📊 Analysis Details")
        
        info_col1, info_col2, info_col3 = st.columns(3)
        
        with info_col1:
            st.markdown(f"""
            <div class="info-card">
                <div class="metric-label">🎯 Primary Prediction</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #0066cc; margin-top: 10px;">
                    {top_prediction}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with info_col2:
            st.markdown(f"""
            <div class="info-card">
                <div class="metric-label">📈 Confidence Level</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #06a77d; margin-top: 10px;">
                    {top_confidence*100:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with info_col3:
            st.markdown(f"""
            <div class="info-card">
                <div class="metric-label">🔢 Total Species</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #00a8e8; margin-top: 10px;">
                    {len(classes)}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Comprehensive Fish Information Section
        st.markdown("---")
        st.markdown("### 📚 Detailed Fish Information")
        
        # Get fish description
        fish_info = fish_descriptions.get(top_prediction, {})
        
        if fish_info:
            # Overview section
            with st.expander("📖 **Overview & Description**", expanded=True):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"""
                    **Scientific Name:** *{fish_info.get('scientific_name', 'N/A')}*
                    
                    **Common Names:** {', '.join(fish_info.get('common_names', []))}
                    
                    **Description:**
                    
                    {fish_info.get('description', 'N/A')}
                    """)
                
                with col2:
                    st.markdown(f"""
                    **Conservation Status:** 
                    
                    🟢 {fish_info.get('conservation_status', 'N/A')}
                    """)
            
            # Habitat section
            with st.expander("🌊 **Habitat & Environment**"):
                st.markdown(f"""
                {fish_info.get('habitat', 'N/A')}
                """)
            
            # Physical Characteristics
            with st.expander("📏 **Physical Characteristics**"):
                char_col1, char_col2 = st.columns(2)
                
                with char_col1:
                    st.markdown(f"""
                    **Appearance:**
                    
                    {fish_info.get('physical_characteristics', 'N/A')}
                    """)
                
                with char_col2:
                    st.markdown(f"""
                    **Size:**
                    
                    {fish_info.get('size', 'N/A')}
                    """)
            
            # Diet & Behavior
            with st.expander("🍽️ **Diet & Behavior**"):
                diet_col1, diet_col2 = st.columns(2)
                
                with diet_col1:
                    st.markdown(f"""
                    **Diet:**
                    
                    {fish_info.get('diet', 'N/A')}
                    """)
                
                with diet_col2:
                    st.markdown(f"""
                    **Behavior:**
                    
                    {fish_info.get('behavior', 'N/A')}
                    """)
            
            # Fishing Tips Section
            with st.expander("🎣 **Fishing Tips & Techniques** (For Fishermen)"):
                st.info(f"""
                **Expert Fishing Tips:**
                
                {fish_info.get('fishing_tips', 'N/A')}
                """)
            
            # Culinary & Nutritional Info
            with st.expander("👨‍🍳 **Culinary Value & Nutrition**"):
                culinary_col1, culinary_col2 = st.columns(2)
                
                with culinary_col1:
                    st.markdown(f"""
                    **Culinary Value:**
                    
                    {fish_info.get('culinary_value', 'N/A')}
                    """)
                
                with culinary_col2:
                    st.markdown(f"""
                    **Nutritional Information:**
                    
                    {fish_info.get('nutritional_info', 'N/A')}
                    """)
            
            # Additional Information
            with st.expander("ℹ️ **Additional Information**"):
                st.markdown(f"""
                {fish_info.get('additional_info', 'N/A')}
                """)
        else:
            st.warning(f"Detailed information not available for {top_prediction}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #999; font-size: 0.9em; padding: 20px;">
    <p>🐟 Fish Species Classifier | Powered by Deep Learning 🤖</p>
    <p>© 2026 | Made with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)