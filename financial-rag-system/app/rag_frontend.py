# rag_frontend.py

import streamlit as st
import requests
import json
import io # We'll use this for file handling

# --- Configuration ---
FASTAPI_BASE_URL = "http://localhost:8000/api"

st.set_page_config(
    page_title="Financial RAG Assistant",
    layout="wide"
)

# Initialize chat history in Streamlit's session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Custom Functions for API Interaction ---

def upload_document(uploaded_file):
    """Handles the file upload POST request to the FastAPI endpoint."""
    st.info(f"Uploading and indexing **{uploaded_file.name}**...")
    
    # FastAPI expects the file as a 'multipart/form-data' field
    # The key in the 'files' dictionary must match the parameter name in your FastAPI endpoint (e.g., 'uploaded_file' or 'file')
    # Based on your Swagger UI, I'm assuming the parameter is 'file'
    files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    
    try:
        response = requests.post(f"{FASTAPI_BASE_URL}/documents/upload", files=files)
        
        if response.status_code == 200:
            st.success("Document uploaded and indexed successfully!")
            st.json(response.json())
        else:
            st.error(f"Upload failed: Status Code {response.status_code}")
            st.json(response.json())
            
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Is the FastAPI server running on http://localhost:8000?")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

def get_collection_stats():
    """Fetches the collection statistics from the FastAPI endpoint."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/collection/stats")
        
        if response.status_code == 200:
            stats = response.json()
            doc_count = stats.get("documents", 0)
            st.metric(label="Total Indexed Documents", value=doc_count)
            # st.json(stats) # Optional: uncomment to see full JSON response
        else:
            st.error(f"Failed to fetch stats: Status Code {response.status_code}")
            
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Is the FastAPI server running on http://localhost:8000?")


def query_rag_system(query):
    """Sends the user query to the RAG system and handles the response."""
    
    # Assuming your API expects a JSON body like: {"query": "..."}
    data = {"query": query}
    
    try:
        response = requests.post(
            f"{FASTAPI_BASE_URL}/query", 
            json=data,
            # Adjust timeout if your LLM takes longer to respond
            timeout=1200000
        )
        
        if response.status_code == 200:
            return response.json().get("answer", "Could not get a clear response from the RAG model.")
        else:
            return f"Error: Failed to get response. Status Code: {response.status_code}. Response: {response.text}"

    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to the RAG server (FastAPI). Please check if it is running."
    except requests.exceptions.Timeout:
        return "Error: Query timed out. The LLM took too long to generate a response."
    except Exception as e:
        return f"An unexpected error occurred during query: {e}"


# --- Header ---
st.title("💰 Financial RAG System")
st.markdown("---")

# --- Sidebar for Management ---
with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload Financial Document (PDF, TXT, etc.)", type=["pdf", "txt", "docx"])
    
    if uploaded_file:
        st.success(f"File **{uploaded_file.name}** ready to index.")
        if st.button("Index Document", key="index_button"):
            upload_document(uploaded_file)
            
    st.markdown("---")
    
    # Simple button to check status
    if st.button("Check Collection Stats", key="stats_button"):
        get_collection_stats()

# --- Main Query Area ---
st.header("Ask for Financial Guidance")

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input from the user
user_query = st.chat_input("Enter your financial question or query...")

if user_query:
    # 1. Display user message and add to history
    st.chat_message("user").write(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Get assistant response from the API
    with st.spinner("Processing RAG query..."):
        assistant_response = query_rag_system(user_query)

    # 3. Display assistant response and add to history
    with st.chat_message("assistant"):
        st.markdown(assistant_response)
        st.session_state.messages.append({"role": "assistant", "content": assistant_response})