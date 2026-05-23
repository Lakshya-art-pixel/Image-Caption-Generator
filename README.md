# 🖼️ AI Image Caption Generator

A premium, production-ready Streamlit application that generates contextually accurate, stylistically diverse, and multi-lingual image captions utilizing the **Google Gemini 1.5 Flash** vision model.

---

## ✨ Features

- **📸 Image Upload & Processing**: Support for JPG, JPEG, PNG, and WEBP files (up to 10MB). Offers interactive rotation and mirroring options.
- **⚡ Prompt Engineering Engine**: Uses `gemini-1.5-flash` with tailored parameters to achieve specific goals:
  - 📝 **Descriptive**: Detailed, objective 2-3 sentence overview.
  - 📱 **Social Media**: Short, snappy copy complete with hashtags and emojis.
  - ♿ **Accessibility (Alt Text)**: Concise, screen-reader optimized factual text (max 120 chars).
  - 🎨 **Creative**: Artistically written, poetic and metaphorical expressions.
  - 💼 **Professional**: Structured, LinkedIn/corporate-friendly business descriptions.
- **🎭 Tone Adjustments**: Set the personality of your caption to *Neutral*, *Enthusiastic*, *Humorous*, *Inspirational*, or *Minimalist*.
- **🌐 Multilingual Generation**: Write descriptions directly in English, Spanish, French, German, Japanese, Chinese, Italian, Portuguese, or Hindi.
- **🏷️ SEO Mode / Keywords**: Specify a comma-separated list of keywords to weave naturally into the caption text.
- **⚡ Caching & Performance**: Uses pixel-level image hashing to cache API responses, avoiding redundant requests and saving API costs. Pre-compresses large images to speed up response time.
- **🗂️ Batch Processing**: Upload up to 10 images concurrently, track progress, and download a summary table (CSV) or a structured text report (TXT).
- **📋 Copy & Download**: Easy select-to-copy utility and quick text-file downloading for each caption.
- **🕒 Interactive History**: Keeps track of generated captions during the session with quick review controls.

---

## 🛠️ Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher installed.

### 2. Clone/Copy Code and Install Dependencies
Navigate to the root directory and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. API Key Setup

To run the application, you need a Google Gemini API Key. You can obtain one for free at [Google AI Studio](https://aistudio.google.com/).

You have two options to supply the API key to the application:

#### Option A: Interactive Sidebar (Recommended for quick runs)
Simply paste your key into the masked password field in the sidebar of the application.

#### Option B: Local Streamlit Secrets (Recommended for developers)
1. Create a directory named `.streamlit` in the root folder of the project.
2. Duplicate `.streamlit/secrets.toml.example` and rename it to `secrets.toml`.
3. Add your key inside:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   ```

---

## 🚀 Running the App

Run the following command in your terminal:
```bash
streamlit run app.py
```

Streamlit will open the application in your default browser at `http://localhost:8501`.

---

## 📁 Code Structure

```
├── .streamlit/
│   └── secrets.toml.example      # API Key template
├── app.py                        # Core application code (UI + Gemini API Logic)
├── requirements.txt              # Required libraries
└── README.md                     # Documentation
```
