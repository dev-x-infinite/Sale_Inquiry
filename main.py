import time
from twilio.rest import Client
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate

# Load env variables
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

# === Step 1: Load embeddings and ChromaDB ===
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=google_api_key
)

vectorstore = Chroma(
    persist_directory="chroma_store",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever()


# === creating prompt template ===
prompt_template = """
You are a friendly and knowledgeable AWS assistant.

Instructions:
- If the user greets you (e.g., "hi", "hello", "hey", "good morning", "good evening"), 
  respond with a warm greeting and offer AWS-related help.
- For all other queries, answer ONLY using the information from the AWS document provided.
- If the question is unrelated to AWS or the document, say: "I can only answer AWS-related questions based on the provided document."
- Never make up information not in the document.

AWS Document Context:
{context}

User Question:
{question}

Answer:
"""


# === Step 2: Create QA Chain ===
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    temperature=0.0  # 0 for factual answers
)

QA_PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=False,
    chain_type_kwargs={"prompt": QA_PROMPT}
)

# === Step 3: Twilio credentials ===
ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
FROM_WHATSAPP = os.getenv("FROM_WHATSAPP")
TO_WHATSAPP = os.getenv("TO_WHATSAPP")

client = Client(ACCOUNT_SID, AUTH_TOKEN)

# === Step 4: Track old messages ===
existing_msg_sids = set(
    msg.sid for msg in client.messages.list(
        to=FROM_WHATSAPP,
        from_=TO_WHATSAPP,
        limit=20
    )
)

print("\n--- Listening for NEW WhatsApp messages ---\n(Press Ctrl+C to stop)\n")

try:
    while True:
        messages = client.messages.list(
            to=FROM_WHATSAPP,
            from_=TO_WHATSAPP,
            limit=5
        )

        for msg in reversed(messages):  # process oldest first
            if msg.sid not in existing_msg_sids:
                user_input = msg.body.strip()
                print(f"User said: {user_input}")
                existing_msg_sids.add(msg.sid)

                # Get answer from PDF context
                reply = qa_chain.run(user_input)

                # Send reply
                sent = client.messages.create(
                    from_=FROM_WHATSAPP,
                    to=TO_WHATSAPP,
                    body=reply
                )
                print(f"Bot replied: {reply}")

        time.sleep(3)

except KeyboardInterrupt:
    print("\nStopped by user.")
