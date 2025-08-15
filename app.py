from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

# === Step 1: Load PDF ===
pdf_path = r"C:\Coding\Sale_Call\aws.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

# === Step 2: Split into chunks ===
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(pages)

# === Step 3: Create embeddings ===
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=google_api_key
)

# === Step 4: Store in Chroma ===
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_store"
)

vectorstore.persist()
print("✅ PDF processed and stored in vector DB successfully.")
