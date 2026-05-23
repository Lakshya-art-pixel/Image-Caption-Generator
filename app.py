import streamlit as st
import google.generativeai as genai
from PIL import Image
import io
import time
import hashlib
import pandas as pd
from google.api_core.exceptions import GoogleAPIError
import datetime

# ==========================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==========================================
st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium UI
st.markdown("""
<style>
    /* Import modern Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    /* Global styles */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Header Gradient Accent */
    .header-container {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(124, 58, 237, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .header-container::before {
        content: "";
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 60%);
        animation: rotate 20s linear infinite;
    }
    
    @keyframes rotate {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .header-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        text-shadow: 0 2px 10px rgba(0,0,0,0.15);
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        font-weight: 300;
        opacity: 0.9;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }
    
    /* Styled Cards for layout */
    .section-card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    /* Output text box styling */
    .caption-box {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.05) 0%, rgba(168, 85, 247, 0.05) 100%);
        border-left: 5px solid #6366F1;
        border-radius: 8px;
        padding: 1.5rem;
        font-size: 1.15rem;
        line-height: 1.6;
        color: #1F2937;
        margin: 1rem 0;
        font-family: 'Plus Jakarta Sans', sans-serif;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.02);
    }
    
    /* Support dark mode detection */
    @media (prefers-color-scheme: dark) {
        .caption-box {
            color: #F3F4F6;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(168, 85, 247, 0.15) 100%);
        }
    }
    
    /* Label improvements */
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Button animations */
    .stButton>button {
        transition: all 0.2s ease-in-out;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(99, 102, 241, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. SESSION STATE INITIALIZATION
# ==========================================
if 'history' not in st.session_state:
    st.session_state.history = []

if 'caption_cache' not in st.session_state:
    st.session_state.caption_cache = {}

# Keep track of active single image transformation
if 'image_rotation' not in st.session_state:
    st.session_state.image_rotation = 0
if 'image_flip' not in st.session_state:
    st.session_state.image_flip = "None"
if 'last_uploaded_file' not in st.session_state:
    st.session_state.last_uploaded_file = None


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def get_image_hash(image):
    """Computes an MD5 hash of the image pixels for reliable caching."""
    img_byte_arr = io.BytesIO()
    # Save as PNG to capture full pixel detail for hashing
    image.save(img_byte_arr, format='PNG')
    return hashlib.md5(img_byte_arr.getvalue()).hexdigest()

def compress_image(image, max_size=(1024, 1024)):
    """Compresses the image down to standard dimensions to optimize API transport."""
    img = image.copy()
    img.thumbnail(max_size, Image.Resampling.LANCZOS)
    return img

def apply_transformations(image, rotation, flip):
    """Applies PIL rotation and flip transformations in sequence."""
    transformed = image.copy()
    
    # Apply rotation (clockwise in UI -> counter-clockwise in PIL)
    if rotation == 90:
        transformed = transformed.rotate(270, expand=True)
    elif rotation == 180:
        transformed = transformed.rotate(180, expand=True)
    elif rotation == 270:
        transformed = transformed.rotate(90, expand=True)
        
    # Apply flip
    if flip == "Horizontal":
        transformed = transformed.transpose(Image.FLIP_LEFT_RIGHT)
    elif flip == "Vertical":
        transformed = transformed.transpose(Image.FLIP_TOP_BOTTOM)
    elif flip == "Both":
        transformed = transformed.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)
        
    return transformed

def validate_api_key(api_key):
    """Validates the Gemini API key by making a minor metadata call."""
    if not api_key:
        return False
    try:
        genai.configure(api_key=api_key)
        # Check if we can list models (standard API key validation check)
        models = genai.list_models()
        for _ in models:
            break
        return True
    except Exception:
        return False

def get_available_models(api_key):
    """Retrieves list of models supporting generateContent for the provided API key."""
    default_models = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-3.5-flash"]
    if not api_key:
        return default_models
    try:
        genai.configure(api_key=api_key)
        models = []
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                name = m.name.replace("models/", "")
                # Filter to only general-purpose vision/text models, avoiding embeddings, TTS, robotics, etc.
                if any(x in name for x in ["flash", "pro", "gemma", "preview"]) and not any(x in name for x in ["embedding", "audio", "robotics", "tts", "clip", "computer-use"]):
                    models.append(name)
        if models:
            # Move preferred models to the front if they exist
            sorted_models = []
            for preferred in ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.0-flash"]:
                if preferred in models:
                    sorted_models.append(preferred)
                    models.remove(preferred)
            sorted_models.extend(sorted(models))
            return sorted_models
        return default_models
    except Exception:
        return default_models

def generate_caption_api(image, style, tone, language, keywords, api_key, model_name="gemini-2.0-flash", max_retries=3):
    """Sends prompt + image to the Gemini API with caching and error retries."""
    # Build unique cache key
    img_hash = get_image_hash(image)
    cache_key = (img_hash, style, tone, language, keywords, model_name)
    
    if cache_key in st.session_state.caption_cache:
        return st.session_state.caption_cache[cache_key], 0.0, True  # Return cached with 0s duration and True cache flag

    # Set API Key
    genai.configure(api_key=api_key)
    
    # Prep prompt instructions based on user specifications
    style_details = {
        "Descriptive": "Provide a detailed, objective scene description (2-3 sentences). Focus on elements like subjects, color palettes, background details, and structural positions.",
        "Social Media": "Write an engaging, trendy caption (1-2 sentences) perfectly tailored for Instagram/TikTok/Twitter. Incorporate 2-3 relevant emojis and 3-5 high-performing hashtags at the bottom.",
        "Accessibility (Alt Text)": "Provide a clear, direct, and factual alt-text description for screen readers (1 sentence, max 120 characters). Avoid subjective interpretation, artistic flourishes, or introductory words.",
        "Creative": "Provide an artistic, poetic, or metaphorical interpretation of the scene (2-3 sentences). Focus on establishing an emotional mood, narrative style, or poetic depth.",
        "Professional": "Provide a formal, business-appropriate, and structured caption (1-2 sentences) suitable for corporate slides, reports, LinkedIn updates, or business marketing materials."
    }
    
    prompt = f"""Generate an image caption with the following specifications:
- Style: {style}
- Tone: {tone}
- Language: {language}
"""

    if keywords:
        prompt += f"- Keywords to incorporate naturally: {keywords}\n"
        
    prompt += f"\nStyle Guidelines:\n{style_details.get(style, '')}\n"
    
    prompt += f"""
Tone Guidelines:
- Neutral: Balanced, objective, factual.
- Enthusiastic: High-energy, positive, exciting.
- Humorous: Witty, playful, amusing.
- Inspirational: Uplifting, profound, thought-provoking.
- Minimalist: Simple, concise, short.

Language:
Translate and write the entire output caption in {language}.

Constraint Rules:
1. If keywords are specified, weave them seamlessly into the flow of the caption.
2. Return ONLY the final caption. Do NOT include prefixes like "Here is your caption:" or explanations.
"""
    
    # Set up model and generation configs
    model = genai.GenerativeModel(model_name)
    
    # Resize image to save transmission time
    compressed_img = compress_image(image)
    
    start_time = time.time()
    
    # Retry mechanism for API robustness (e.g. rate limit 429 backoff)
    retries = 0
    backoff_factor = 2
    while retries < max_retries:
        try:
            response = model.generate_content([prompt, compressed_img])
            duration = time.time() - start_time
            caption_text = response.text.strip()
            
            # Save into cache
            st.session_state.caption_cache[cache_key] = caption_text
            return caption_text, duration, False
            
        except GoogleAPIError as e:
            if "429" in str(e) or "limit" in str(e).lower() or "exhausted" in str(e).lower():
                retries += 1
                if retries >= max_retries:
                    raise e
                time.sleep(backoff_factor ** retries)
            else:
                raise e
        except Exception as e:
            raise e


# ==========================================
# 4. APP HEADER
# ==========================================
st.markdown("""
<div class="header-container">
    <h1 class="header-title">🖼️ AI Image Caption Generator</h1>
    <p class="header-subtitle">Generate contextually rich, styled, and multi-lingual captions using Google Gemini 1.5 Flash</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. SIDEBAR: SETTINGS & KEY MANAGEMENT
# ==========================================
st.sidebar.markdown("### 🔑 API Authentication")

# API key hierarchy: 1. Session state input / 2. Streamlit secrets
try:
    secrets_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secrets_key = ""

api_key_input = st.sidebar.text_input(
    "Enter Gemini API Key:",
    type="password",
    value=st.session_state.get("api_key", secrets_key),
    help="Get a key from Google AI Studio. Storing in .streamlit/secrets.toml is also supported."
)

if api_key_input:
    st.session_state.api_key = api_key_input

# API validation visual indicators
if st.session_state.get("api_key"):
    with st.sidebar:
        with st.spinner("Validating API Key..."):
            is_valid = validate_api_key(st.session_state.api_key)
        if is_valid:
            st.success("API Key is Valid!")
            if "available_models" not in st.session_state:
                st.session_state.available_models = get_available_models(st.session_state.api_key)
        else:
            st.error("Invalid API Key. Please verify and try again.")
            st.session_state.pop("available_models", None)
else:
    st.sidebar.warning("⚠️ API Key required to run generation.")
    st.sidebar.info("💡 You can create an API key at [Google AI Studio](https://aistudio.google.com/).")
    st.session_state.pop("available_models", None)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Configuration")

# Model Selection
available_models = st.session_state.get("available_models", ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-3.5-flash"])
model_option = st.sidebar.selectbox(
    "Gemini Model:",
    available_models,
    help="Select the vision model for caption generation. Discovered models will list here."
)

# Operation Mode Toggle
app_mode = st.sidebar.radio(
    "Operation Mode:",
    ["Single Image Mode", "Batch Processing Mode"]
)

# Caption customizers
style_option = st.sidebar.radio(
    "Caption Style:",
    ["Descriptive", "Social Media", "Accessibility (Alt Text)", "Creative", "Professional"]
)

tone_option = st.sidebar.selectbox(
    "Caption Tone:",
    ["Neutral", "Enthusiastic", "Humorous", "Inspirational", "Minimalist"]
)

language_option = st.sidebar.selectbox(
    "Language Output:",
    ["English", "Spanish", "French", "German", "Japanese", "Chinese", "Italian", "Portuguese", "Hindi"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏷️ SEO & Custom Keywords")
keywords_input = st.sidebar.text_input(
    "Keywords (comma separated):",
    placeholder="e.g. photography, travel, aesthetic",
    help="Weave these words naturally into the generated caption."
)


# ==========================================
# 6. MAIN PANEL - CONTENT AREA
# ==========================================
if app_mode == "Single Image Mode":
    st.markdown("### 📤 Upload & Customize")
    
    # Grid layout: Side by side columns for image preview & configuration
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("##### 1. Select Image")
        uploaded_file = st.file_uploader(
            "Upload an image (Max 10MB)",
            type=["jpg", "jpeg", "png", "webp"],
            help="Supported formats: JPG, JPEG, PNG, WEBP"
        )
        
        # Reset transformations if a brand-new file is uploaded
        if uploaded_file != st.session_state.last_uploaded_file:
            st.session_state.image_rotation = 0
            st.session_state.image_flip = "None"
            st.session_state.last_uploaded_file = uploaded_file
            
        if uploaded_file is not None:
            # File size limit checks
            file_bytes = uploaded_file.getvalue()
            if len(file_bytes) > 10 * 1024 * 1024:
                st.error("File is larger than 10MB limit. Please upload a smaller image.")
            else:
                try:
                    # Open Pil Image
                    pil_img = Image.open(io.BytesIO(file_bytes))
                    
                    # Quick adjustments area
                    st.markdown("###### ⚙️ Image Quick Adjustments")
                    adj_col1, adj_col2 = st.columns(2)
                    with adj_col1:
                        rot_click = st.button("🔄 Rotate 90° Clockwise")
                        if rot_click:
                            st.session_state.image_rotation = (st.session_state.image_rotation + 90) % 360
                    with adj_col2:
                        flip_option = st.selectbox(
                            "Mirror/Flip:",
                            ["None", "Horizontal", "Vertical", "Both"],
                            index=["None", "Horizontal", "Vertical", "Both"].index(st.session_state.image_flip)
                        )
                        st.session_state.image_flip = flip_option
                    
                    # Apply active transformations
                    transformed_img = apply_transformations(
                        pil_img, 
                        st.session_state.image_rotation, 
                        st.session_state.image_flip
                    )
                    
                    # Display preview image with responsive sizing
                    st.image(transformed_img, caption="Active Image Preview", width="stretch")
                    
                except Exception as e:
                    st.error(f"Error loading image: {str(e)}. Please check if file is corrupted.")
        else:
            # Placeholder display
            st.info("ℹ️ Upload an image to view details and start captioning.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("##### 2. Generation Panel")
        
        # Check upload state
        if uploaded_file is not None and 'transformed_img' in locals():
            st.markdown("##### Settings Summary:")
            st.caption(f"**Style:** {style_option} | **Tone:** {tone_option} | **Language:** {language_option}")
            if keywords_input:
                st.caption(f"**Keywords:** {keywords_input}")
            
            # Action button
            generate_clicked = st.button(
                "✨ Generate Caption", 
                type="primary", 
                width="stretch",
                disabled=not st.session_state.get("api_key")
            )
            
            if not st.session_state.get("api_key"):
                st.warning("Please insert a valid Gemini API Key in the sidebar to activate caption generation.")
                
            # Placeholders for results
            caption_placeholder = st.empty()
            metrics_placeholder = st.empty()
            actions_placeholder = st.empty()
            
            if generate_clicked:
                with st.spinner("🧠 Gemini is analyzing image pixels & generating caption..."):
                    try:
                        # Call Generation
                        caption, duration, from_cache = generate_caption_api(
                            transformed_img,
                            style_option,
                            tone_option,
                            language_option,
                            keywords_input,
                            st.session_state.api_key,
                            model_name=model_option
                        )
                        
                        # Save execution details in History
                        # Wait, let's only append history if it's not already in history to keep it clean
                        history_item = {
                            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "image_name": uploaded_file.name,
                            "caption": caption,
                            "style": style_option,
                            "tone": tone_option,
                            "language": language_option,
                            "keywords": keywords_input if keywords_input else "None"
                        }
                        
                        # Add to history if unique
                        if not any(h['caption'] == caption for h in st.session_state.history):
                            st.session_state.history.append(history_item)
                        
                        # Render results
                        with caption_placeholder:
                            st.markdown(f'<div class="caption-box">{caption}</div>', unsafe_allow_html=True)
                        
                        # Character/word counts + elapsed info
                        char_count = len(caption)
                        word_count = len(caption.split())
                        
                        with metrics_placeholder:
                            metrics_cols = st.columns(3)
                            with metrics_cols[0]:
                                st.metric("Words", word_count)
                            with metrics_cols[1]:
                                st.metric("Characters", char_count)
                            with metrics_cols[2]:
                                if from_cache:
                                    st.metric("Generation Time", "Cached", help="Loaded instantly from session cache")
                                else:
                                    st.metric("Generation Time", f"{duration:.2f}s")
                        
                        # Quick utilities (Copy caption, download text file)
                        with actions_placeholder:
                            col_c, col_d = st.columns(2)
                            with col_c:
                                # Streamlit standard way of easy copy paste
                                st.text_area("Select and Copy (Ctrl+C):", value=caption, height=70, label_visibility="collapsed")
                                st.caption("👆 Click inside the box above to quickly select and copy.")
                            with col_d:
                                st.download_button(
                                    label="💾 Download as TXT",
                                    data=caption,
                                    file_name=f"caption_{int(time.time())}.txt",
                                    mime="text/plain",
                                    width="stretch"
                                )
                                if from_cache:
                                    st.toast("⚡ Loaded caption from session cache!", icon="⚡")
                                else:
                                    st.toast("🎉 Caption generated successfully!", icon="🎉")
                                    
                    except Exception as e:
                        st.error(f"Generation failed: {str(e)}")
                        st.info("💡 Double-check your API Key permissions, rate limits, or try generating again.")
        else:
            st.warning("Please upload a valid image in the left panel to unlock the Generation Panel.")
        
        st.markdown('</div>', unsafe_allow_html=True)

elif app_mode == "Batch Processing Mode":
    st.markdown("### 🗂️ Batch Processing Dashboard")
    st.info("Upload multiple images and generate consistent styling captions for all images at once.")
    
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    batch_files = st.file_uploader(
        "Upload Images for Batch Captioning (Max 10 images)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Upload multiple image files"
    )
    
    if batch_files:
        if len(batch_files) > 10:
            st.warning("⚠️ You uploaded more than 10 files. Only the first 10 will be processed.")
            batch_files = batch_files[:10]
            
        st.write(f"Files Selected: `{len(batch_files)}`")
        
        # Generation control
        start_batch = st.button(
            "🚀 Start Batch Generation", 
            type="primary",
            disabled=not st.session_state.get("api_key")
        )
        
        if not st.session_state.get("api_key"):
            st.warning("Please insert a valid Gemini API Key in the sidebar to activate batch captioning.")
            
        if start_batch and st.session_state.get("api_key"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            
            for idx, file in enumerate(batch_files):
                # Update progress
                progress_percent = int((idx / len(batch_files)) * 100)
                progress_bar.progress(progress_percent)
                status_text.text(f"Processing ({idx+1}/{len(batch_files)}): {file.name}...")
                
                try:
                    img_bytes = file.getvalue()
                    pil_img = Image.open(io.BytesIO(img_bytes))
                    
                    caption, duration, from_cache = generate_caption_api(
                        pil_img,
                        style_option,
                        tone_option,
                        language_option,
                        keywords_input,
                        st.session_state.api_key,
                        model_name=model_option
                    )
                    
                    # Add to result records
                    results.append({
                        "Filename": file.name,
                        "Caption": caption,
                        "Style": style_option,
                        "Tone": tone_option,
                        "Language": language_option,
                        "Duration (s)": f"{duration:.2f}" if not from_cache else "Cached"
                    })
                    
                    # Add to session history as well
                    history_item = {
                        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "image_name": file.name,
                        "caption": caption,
                        "style": style_option,
                        "tone": tone_option,
                        "language": language_option,
                        "keywords": keywords_input if keywords_input else "None"
                    }
                    if not any(h['caption'] == caption for h in st.session_state.history):
                        st.session_state.history.append(history_item)
                        
                except Exception as e:
                    results.append({
                        "Filename": file.name,
                        "Caption": f"Error generating: {str(e)}",
                        "Style": style_option,
                        "Tone": tone_option,
                        "Language": language_option,
                        "Duration (s)": "Error"
                    })
                
                # Sleep briefly between processing to be kind to API limits
                time.sleep(0.5)
                
            progress_bar.progress(100)
            status_text.success("🎉 Batch generation completed!")
            
            # Show results in a clean table
            df_results = pd.DataFrame(results)
            st.dataframe(df_results, width="stretch")
            
            # Download Options
            st.markdown("##### 📥 Export Batch Captions")
            exp_col1, exp_col2 = st.columns(2)
            
            # CSV Download
            with exp_col1:
                csv_data = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="CSV Table Export",
                    data=csv_data,
                    file_name=f"batch_captions_{int(time.time())}.csv",
                    mime="text/csv",
                    width="stretch"
                )
            
            # TXT Consolidated Download
            with exp_col2:
                txt_summary = ""
                for record in results:
                    txt_summary += f"File: {record['Filename']}\nCaption: {record['Caption']}\n{'-'*40}\n"
                st.download_button(
                    label="Consolidated Text Export",
                    data=txt_summary,
                    file_name=f"batch_captions_summary_{int(time.time())}.txt",
                    mime="text/plain",
                    width="stretch"
                )
    else:
        st.info("ℹ️ Upload 1 or more images to get started with batch processing.")
    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# 7. CAPTION HISTORY TAB / ACCORDION
# ==========================================
st.markdown("---")
with st.expander("🕒 Session Caption History", expanded=False):
    if st.session_state.history:
        # Create clear button
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
            
        # Display logs
        for idx, item in enumerate(reversed(st.session_state.history)):
            st.markdown(f"""
            **Time:** `{item['timestamp']}` | **Image:** `{item['image_name']}`
            - **Style:** {item['style']} | **Tone:** {item['tone']} | **Language:** {item['language']} | **Keywords:** `{item['keywords']}`
            """)
            st.markdown(f'<div class="caption-box" style="margin-top: 5px;">{item["caption"]}</div>', unsafe_allow_html=True)
            st.markdown("---")
    else:
        st.caption("No captions generated yet in this session. Captions will appear here once generated.")
