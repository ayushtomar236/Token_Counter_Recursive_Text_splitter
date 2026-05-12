import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken

# Page configuration
st.set_page_config(page_title="Recursive Token Splitter", layout="wide")

st.title("✂️ Recursive Token Splitter Lab")
st.markdown("Monitor your **Token Counts** to ensure your chunks fit within LLM context windows.")

# Sidebar for Configuration
st.sidebar.header("Split Settings")

# Tokenizer Selection
encoding_name = st.sidebar.selectbox(
    "Select Tokenizer (Encoding)",
    ["cl100k_base", "p50k_base", "gpt2"],
    help="cl100k_base is used for GPT-4 and GPT-3.5-Turbo."
)

# Configuration for splitting
sep_input = st.sidebar.text_input("Separators (comma separated)", value=r"\n\n, \n,  ,")
separators = [s.strip().replace(r"\n", "\n") for s in sep_input.split(",")]

chunk_size = st.sidebar.number_input("Chunk Size (Characters)", value=500, step=50)
chunk_overlap = st.sidebar.number_input("Chunk Overlap (Characters)", value=50, step=10)

# Initialize Tokenizer function
def get_token_count(text: str, encoding_name: str) -> int:
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))

# Main UI Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Text")
    user_text = st.text_area(
        "Paste your document here:", 
        height=400, 
        placeholder="Paste text here..."
    )

if user_text:
    # Initialize the Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators
    )
    
    # Process the chunks
    chunks = text_splitter.split_text(user_text)
    
    with col2:
        st.subheader(f"Output: {len(chunks)} Chunks")
        
        for i, chunk in enumerate(chunks):
            t_count = get_token_count(chunk, encoding_name)
            
            # Color code warning if chunk is potentially too large for some use cases
            label = f"Chunk {i+1} — {t_count} Tokens ({len(chunk)} chars)"
            
            with st.expander(label):
                st.code(chunk, language=None)
                st.caption(f"Encoding used: {encoding_name}")
                
    # Data summary metrics
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Characters", len(user_text))
    m2.metric("Total Tokens", get_token_count(user_text, encoding_name))
    m3.metric("Total Chunks", len(chunks))
    
    avg_tokens = int(sum(get_token_count(c, encoding_name) for c in chunks)/len(chunks)) if chunks else 0
    m4.metric("Avg Tokens/Chunk", avg_tokens)
else:
    st.info("👈 Enter some text on the left to see the token breakdown!")