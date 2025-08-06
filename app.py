import os
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader

# Load API Key from Streamlit Secrets
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

# Streamlit UI
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 Chat with your PDF (BY_AMAR)")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success("PDF uploaded successfully!")

    # Step 1: Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Step 2: Split text into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    # Step 3: Convert text chunks to embeddings & store in FAISS
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Step 4: Create a conversation chain
    llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-4o-mini")
    chain = ConversationalRetrievalChain.from_llm(
        llm,
        vector_store.as_retriever(),
        return_source_documents=True
    )

    # Step 5: Chat UI
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.text_input("Ask something about the PDF:")

    if user_input:
        response = chain.invoke({
            "question": user_input,
            "chat_history": st.session_state.chat_history
        })
        answer = response["answer"]

        # Add to chat history
        st.session_state.chat_history.append((user_input, answer))

        # Display chat
        for q, a in st.session_state.chat_history:
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Bot:** {a}")
