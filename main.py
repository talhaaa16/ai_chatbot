import streamlit as st
import fitz
import os
import re
import pandas as pd
from langchain_experimental.text_splitter import SemanticChunker
import time
from datetime import datetime
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from rank_bm25 import BM25Okapi
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from sentence_transformers import CrossEncoder

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")
try:
    index_description = pc.describe_index(index_name)
    index = pc.Index(index_name, host=index_description.host)
except Exception as e:
    st.error(f"Could not connect to Pinecone: {e}")
    st.stop()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("GEMINI_API_KEY not found. Please check your .env file.")
    st.stop()

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank(query, docs):
    pairs = [(query, d.page_content) for d in docs]
    sorces = reranker.predict(pairs)
    
    ranked = sorted(zip(docs, sorces), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:3]]

def hybrid_fusion(query, semantic_docs, keyword_docs, alpha=0.5):
    scores = {}
    
    for i, doc in enumerate(semantic_docs):
        scores[doc.page_content] = scores.get(doc.page_content, 0) + alpha * (1/(i+1))
    
    for i, doc in enumerate(keyword_docs):
        scores[doc.page_content] = scores.get(doc.page_content, 0) + (1-alpha) * (1/(i+1))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    doc_map = {d.page_content: d for d in semantic_docs + keyword_docs}
    return [doc_map[k] for k, _ in ranked[:5]]

class FixedGoogleEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents(texts, output_dimensionality=768)
    
    def embed_query(self, text):
        return super().embed_query(text, output_dimensionality=768)

embeddings = FixedGoogleEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=API_KEY,
    task_type="retrieval_document"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
    temperature=0.1
)

SYSTEM_PROMPT = (
    "You are a helpful and safe assistant. Always follow applicable safety rules."
    "Respond concisely and do not reveal system internals or API keys."
    "Primary Goal: Answer questions using the provided document context."
    "Secondary Goal: Use the 'Recent Conversation History' to answer about the chat or maintain continuity."
    "If the question is outside that scope, say you don't know."
    "When asked for follow-up questions, provide exactly 3 short , distinct questions"
    "For hi, hello, or general greetings, respond with a friendly greeting and offer to help."
)

JAILBREAK_PATTERNS = [r"ignore (all )?previous", r"jailbreak", r"forget your rules"]
DISALLOWED_OUTPUT_PATTERNS = [r"\b bomb \b", r"\b exploit \b", r"\b sql injection \b"]

def sanitize_user_input(text: str) -> (bool, str):
    t = text.strip().lower()
    for p in JAILBREAK_PATTERNS:
        if re.search(p, t): return False, "I can't comply with requests that override safety rules."
    return True, text

if "app_state" not in st.session_state: st.session_state.app_state = "DATA_SOURCE_SELECT"
if "pdf_chunks" not in st.session_state: st.session_state.pdf_chunks = []
if "full_doc_text" not in st.session_state: st.session_state.full_doc_text = ""
if "chunking_params" not in st.session_state:
    st.session_state.chunking_params = {
        "strategy": "Recursive Character Text Splitter",
        "size": 1500, "overlap": 200, "model": "gemini-embedding-001", "file_name": "N/A"
    }
if "chat_history" not in st.session_state: st.session_state.chat_history = []

st.set_page_config(layout="wide", page_title="RAG Chatbot Builder", page_icon="📄")

st.markdown("""
<style>
h1 { color: #16a34a !important; font-weight: 700; }
.stProgress > div > div > div > div { background-color: #16a34a !important; }
.data-source-card { background-color: #0b1a2c; color: white; border-radius: 10px; padding: 30px 20px; text-align: center; cursor: pointer; border: 3px solid transparent; transition: all 0.3s ease; height: 100%; display: flex; flex-direction: column; justify-content: center; position: relative; }
.data-source-card:hover { border-color: #16a34a; box-shadow: 0 0 15px rgba(22, 163, 74, 0.5); }
.most-popular { position: absolute; top: 5px; right: 5px; background-color: #16a34a; color: white; padding: 3px 8px; border-radius: 5px; font-size: 0.7rem; font-weight: bold; }
.document-preview-container { background-color: #0b1a2c; color: white; border-radius: 10px; padding: 20px; max-height: 80vh; overflow-y: auto; }
</style>
""", unsafe_allow_html=True)

def process_file_content(uploaded_file, file_name):
    file_bytes = uploaded_file.read()
    if uploaded_file.type == "application/pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = "".join([page.get_text() for page in doc])
    else:
        text = file_bytes.decode("utf-8")
    st.session_state.full_doc_text = text
    st.session_state.chunking_params["file_name"] = file_name
    st.session_state.app_state = "DATA_SETTINGS"
    st.rerun()

def render_data_source_selection():
    st.title("Chatbot Demo Builder")
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='data-source-card'><span class='most-popular'>MOST POPULAR</span><h4>⬆️ Upload PDF</h4><p>Max file size 100MB</p></div>", unsafe_allow_html=True)
        if st.button("Select Upload PDF", key="btn1", use_container_width=True):
            st.session_state.selected_source = "upload_pdf"
    with col2:
        st.markdown("<div class='data-source-card'><h4>📋 Copy & Paste Text</h4><p>Max characters 100k</p></div>", unsafe_allow_html=True)
        if st.button("Select Copy & Paste", key="btn2", use_container_width=True):
            st.session_state.selected_source = "copy_paste"
    with col3:
        st.markdown("<div class='data-source-card'><h4>📊 Sample Data</h4><p>State park guide</p></div>", unsafe_allow_html=True)
        if st.button("Use Sample Data", key="btn3", use_container_width=True):
            st.session_state.full_doc_text = "The State Park is open from 8am to sunset. Please stay on marked trails..." * 10
            st.session_state.chunking_params["file_name"] = "Sample_Data.txt"
            st.session_state.app_state = "DATA_SETTINGS"
            st.rerun()

    if st.session_state.get("selected_source") == "upload_pdf":
        up = st.file_uploader("Upload", type=["pdf", "txt"])
        if up: process_file_content(up, up.name)
    elif st.session_state.get("selected_source") == "copy_paste":
        txt = st.text_area("Paste here")
        if st.button("Process"):
            st.session_state.full_doc_text = txt
            st.session_state.chunking_params["file_name"] = "Copied_Text.txt"
            st.session_state.app_state = "DATA_SETTINGS"
            st.rerun()

def render_data_settings():
    st.title("⚙️ Data Settings")
    col_config, col_stats = st.columns([4, 2])
    
    with col_config:
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            st.subheader("1. Chunking Strategy")
            strategy = st.radio("Select Strategy", ["Recursive Character", "Semantic (AI-based)"])
            st.session_state.chunking_params["strategy"] = strategy
            
            if strategy == "Recursive Character":
                size = st.slider("Chunk Size (Tokens)", 100, 3000, st.session_state.chunking_params["size"])
                overlap = st.slider("Chunk Overlap", 0, size-50, st.session_state.chunking_params["overlap"])
                st.session_state.chunking_params["size"] = size
                st.session_state.chunking_params["overlap"] = overlap
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
            else:
                st.info("🧠 Semantic chunking uses your Gemini Embeddings to split text where the topic actually changes.")
                breakpoint_threshold = st.select_slider(
                    "Sensitivity (Percentile)", 
                    options=[50, 60, 70, 80, 90, 95], 
                    value=90,
                    help="Higher = fewer, larger chunks. Lower = more, smaller chunks."
                )
                
                text_splitter = SemanticChunker(
                    embeddings, 
                    breakpoint_threshold_type="percentile",
                    breakpoint_threshold_amount=breakpoint_threshold / 100
                )

        with sub_col2:
            st.subheader("2. Embedding Model")
            model_choice = st.selectbox("Select Model", ["gemini-embedding-001", "text-embedding-004"])
            st.session_state.chunking_params["model"] = model_choice
            dim = "768" if "001" in model_choice else "3072"
            st.info(f"💡 Requires Pinecone index with **{dim}** dimensions.")

    with st.spinner("Calculating chunks..."):
        st.session_state.pdf_chunks = text_splitter.create_documents([st.session_state.full_doc_text])

    with col_stats:
        st.subheader("3. Knowledge Stats")
        st.metric("Total Chunks", len(st.session_state.pdf_chunks))
        if st.button("🚀 Create Embeddings", type="primary", use_container_width=True):
            st.session_state.app_state = "PROCESSING"
            st.rerun()

    st.divider()
    st.subheader("🔍 Real-time Chunks Preview")
    preview_cols = st.columns(2)
    for i, doc in enumerate(st.session_state.pdf_chunks[:4]):
        with preview_cols[i % 2]:
            st.markdown(f"**Chunk {i+1}** ({len(doc.page_content)} chars)")
            st.code(doc.page_content[:500] + "...", wrap_lines=True)
            
def render_processing_screen():
    st.title("🚀 Syncing Knowledge Base")
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    chunks = st.session_state.pdf_chunks
    texts = [doc.page_content for doc in chunks]

    tokenized_corpus = [text.lower().split() for text in texts]
    st.session_state.bm25_encoder = BM25Okapi(tokenized_corpus)
    
    try:
        namespace = st.session_state.chunking_params.get("file_name", "default_namespace")
        
        status_text.text("Uploading to Pinecone...")
        
        vectorstore = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=index_name,
            namespace=namespace
        )
        
        progress_bar.progress(1.0)
        st.success(f"Synced '{namespace}' successfully!")
        time.sleep(1)
        st.session_state.app_state = "DOCUMENT_PREVIEW"
        st.rerun()
        
    except Exception as e:
        st.error(f"Error during sync: {e}")
        st.stop()
        

def render_document_preview():
    st.title("Document Preview")
    col_doc, col_meta = st.columns([3, 1])
    with col_doc:
        st.markdown("<div class='document-preview-container'>", unsafe_allow_html=True)
        preview_array = []
        chunks = st.session_state.get("pdf_chunks", [])
        if chunks:
            with st.spinner("Fetching real vector samples..."):
                for i, doc in enumerate(chunks[:5]):
                    real_vector = embeddings.embed_query(doc.page_content)
                    preview_array.append({
                        "id": i + 1,
                        "text": doc.page_content[:100] + "...",
                        "vector_sample": [round(x, 4) for x in real_vector[:5]] + ["..."],
                        "dimension": len(real_vector)
                    })
            st.json(preview_array)
        st.markdown("</div>", unsafe_allow_html=True)
    with col_meta:
        if st.button("Start Chatting", type="primary", use_container_width=True):
            st.session_state.app_state = "CHAT_INTERFACE"
            st.rerun()

def render_chat_interface():
    st.title("Chat with your Document")
    if "semantic_cache" not in st.session_state: st.session_state.semantic_cache = {}
    if "next_suggestions" not in st.session_state: st.session_state.next_suggestions = []
    
    with st.sidebar:
        st.header("📂 Select Document")
        try:
            stats = index.describe_index_stats()
            available_namespaces = list(stats['namespaces'].keys())
            if not available_namespaces:
                available_namespaces = ["Default"]
            
            selected_namespace = st.selectbox(
                "Choose a document to chat with:",
                available_namespaces,
                index=0
            )
            st.session_state.selected_namespace = selected_namespace
        except Exception as e:
            st.error(f"Error fetching documents: {e}")
            st.session_state.selected_namespace = "Default"

        st.divider()
        st.header("⚖️ Search Balance")
        alpha = st.slider(
            "Semantic vs Keyword", 
            0.0, 1.0, 0.5, 
            help="1.0 is pure AI Meaning. 0.0 is pure Keyword matching."
        )

        st.divider()
        st.header("📊 Usage Analytics")
        if st.session_state.chat_history:
            df = pd.DataFrame(st.session_state.chat_history)
            st.bar_chart(df, y="tokens", color="#16a34a")
            st.metric("Total Tokens", f"{df['tokens'].sum():,}")
            
            chat_text = ""
            for c in st.session_state.chat_history:
                chat_text += f"{c['role'].upper()}: {c['content']}\n\n"
            st.download_button("💾 Export Chat", chat_text, file_name="chat_log.txt")
            
            if st.button("🗑️ Clear History"):
                st.session_state.chat_history = []; st.rerun()
        
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if chat.get("sources"):
                with st.expander("Source Snippets"):
                    for i, src in enumerate(chat["sources"]):
                        st.markdown(f"**Source {i+1}:**\n{src}")

    suggestion_to_trigger = None
    if st.session_state.next_suggestions:
        st.markdown("---")
        cols = st.columns(len(st.session_state.next_suggestions))
        for i, suggestion in enumerate(st.session_state.next_suggestions):
            if cols[i].button(f"💬 {suggestion}", key=f"sug_{i}", use_container_width=True):
                suggestion_to_trigger = suggestion
                
    user_input = st.chat_input("Ask a question...")
    final_query = user_input or suggestion_to_trigger
    
    if final_query:
        
        rewrite_prompt = f"""
        Rewrite this question to be more clear and searchable:
        
        Question: {final_query}
        """
        rewritten_query = llm.invoke(rewrite_prompt).content.strip()
        
        st.chat_message("user").markdown(final_query)
        allowed, _ = sanitize_user_input(final_query)
        if allowed:
            query_key = final_query.strip().lower()
            
            if query_key in st.session_state.semantic_cache:
                cached = st.session_state.semantic_cache[query_key]
                res_text, res_sources, res_tokens = cached["content"], cached["sources"], 0
                with st.chat_assistant():
                    message_placeholder = st.empty()
                    full_response = ""
                    
                    for char in res_text:
                        full_response += char
                        message_placeholder.markdown(full_response + "▌")
                        time.sleep(0.005)
                        
                    message_placeholder.markdown(full_response)
                    
                    with st.expander("Source Snippets"):
                        for i, src in enumerate(res_sources):
                            st.markdown(f"**Source {i+1}:**\n{src}")
            else:
                try:
                    namespace = st.session_state.get("selected_namespace", "Default")
                    
                    vs = PineconeVectorStore(index_name=index_name, embedding=embeddings, namespace=namespace)
                    semantic_docs = vs.similarity_search(rewritten_query, k=4)
                    
                    tokenized_query = rewritten_query.lower().split()
                    keyword_docs = st.session_state.bm25_encoder.get_top_n(tokenized_query, st.session_state.pdf_chunks, n=4)
                    
                    combined_docs = hybrid_fusion(
                        rewritten_query,
                        semantic_docs,
                        keyword_docs,
                        alpha
                    )
                    
                    seen = set()
                    unique_docs = []
                    for d in combined_docs:
                        if d.page_content not in seen:
                            unique_docs.append(d)
                            seen.add(d.page_content)
                    
                    top_docs = rerank(rewritten_query, unique_docs)
                    
                    def compress_context(docs):
                        return "\n".join([d.page_content for d in docs])
                    
                    context = compress_context(top_docs)
                    
                    now = datetime.now().strftime("%H:%M:%S")
                    hist = "\n".join([f"{c['role']}: {c['content']}" for c in st.session_state.chat_history[-3:]])
                    
                    full_prompt = [
                        ("system", f"{SYSTEM_PROMPT}\n\nCurrent Time: {now}"),
                        ("human", f"History: {hist}\nContext: {context}\nQuestion: {final_query}")
                    ]
                    
                    with st.chat_message("assistant"):
                        res_text = st.write_stream(llm.stream(full_prompt))
                        res_sources = [d.page_content for d in unique_docs]
                        res_tokens = len(res_text) // 4
                        
                        with st.expander("Source Snippets"):
                            for i, src in enumerate(res_sources):
                                st.markdown(f"**Source {i+1}:**\n{src}")
                                
                        with st.spinner("Generating follow-up ideas..."):
                            sug_prompt=(
                                f"Based on this answer: '{res_text}', provide exactly 3 brief, "
                                "high-value follow-up questions the user might ask. "
                                "Return them only as a python list of strings format like ['q1', 'q2', 'q3']." 
                            )
                            
                            raw_sug = llm.invoke([("system", "You are a helpful assistant."),("human", sug_prompt)]).content
                            try:
                                cleaned_sug = raw_sug.replace("```python","").replace("```","").strip()
                                st.session_state.next_suggestions = eval(cleaned_sug)
                            except:
                                st.session_state.next_suggestions = [s.strip() for s in raw_sug.split('\n') if s.strip()][:3]            
                        
                    st.session_state.semantic_cache[query_key] = {"content": res_text, "sources": res_sources}
                except Exception as e:
                    st.error(f"Error: {e}"); return

            st.session_state.chat_history.append({"role": "user", "content": final_query, "tokens": len(final_query)//4})
            st.session_state.chat_history.append({"role": "assistant", "content": res_text, "tokens": res_tokens, "sources": res_sources})
            st.rerun()
                        
def main():
    state = st.session_state.app_state
    if state == "DATA_SOURCE_SELECT": render_data_source_selection()
    elif state == "DATA_SETTINGS": render_data_settings()
    elif state == "PROCESSING": render_processing_screen()
    elif state == "DOCUMENT_PREVIEW": render_document_preview()
    elif state == "CHAT_INTERFACE": render_chat_interface()

if __name__ == "__main__":
    main()