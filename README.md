# 📄 RAG Chatbot Builder

A professional, feature-rich **RAG (Retrieval-Augmented Generation) Chatbot Builder** powered by **Google Gemini** and **Pinecone**. This application allows users to upload documents, configure chunking strategies, and build a customized AI assistant with hybrid search capabilities (Semantic + Keyword).

---

## 🚀 Key Features

- **Multi-Source Data Ingestion**:
  - ⬆️ **PDF/TXT Upload**: Support for large files (up to 100MB).
  - 📋 **Copy & Paste**: Direct text input for quick prototyping.
  - 📊 **Sample Data**: One-click demo with pre-loaded content.
- **Advanced Chunking Strategies**:
  - **Recursive Character Splitter**: Fixed-size window with overlap.
  - **Semantic Chunking**: AI-driven splitting based on topic changes using Gemini embeddings.
- **Hybrid Search Engine**:
  - Combines **Semantic AI Meaning** (Pinecone) with **Keyword Matching** (BM25).
  - Adjustable search balance via a simple slider.
- **Modern UI/UX**:
  - Professional Dark Mode interface.
  - Wizard-style workflow (Source Selection → Settings → Sync → Chat).
  - Real-time chunking preview and usage analytics.
- **Safety & Robustness**:
  - Built-in jailbreak detection and output sanitization.
  - Semantic caching for repeated queries to save API costs.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM**: [Google Gemini 2.5 Flash](https://aistudio.google.com/)
- **Embeddings**: `models/gemini-embedding-001`
- **Vector Database**: [Pinecone](https://www.pinecone.io/)
- **Framework**: [LangChain](https://www.langchain.com/)
- **Hybrid Search**: `BM25Okapi`

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd RAG
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/ビン/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add your credentials:
```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
```

### 5. Run the Application
```bash
streamlit run main.py
```

---

## 📖 Usage Guide

1.  **Select Data Source**: Upload a PDF or paste text to start.
2.  **Configure Settings**: Choose between Recursive or Semantic chunking. Adjust chunk size and overlap.
3.  **Create Embeddings**: Click "Create Embeddings" to sync your knowledge base to Pinecone.
4.  **Chat**: Ask questions! Use the sidebar to adjust the **Search Balance** between AI Meaning and Keyword matching.

---

## 🔒 Security & Privacy

This application includes a `sanitize_user_input` layer that prevents:
- Jailbreak attempts (e.g., "ignore previous instructions").
- Generation of restricted keywords (e.g., "exploit", "sql injection").
- API key leaks through system prompt guards.

---

Developed with ❤️ by [Talha](https://github.com/talhaaa16)
