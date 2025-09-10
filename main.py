import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from docx import Document
import gradio as gr
import uuid
import shutil

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

def initialize_database():
    doc = Document("./docs/abstract.docx")
    full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    
    def chunk_text(text, chunk_size=500, overlap=50):
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return chunks
    
    doc_list = chunk_text(full_text, chunk_size=500, overlap=50)
    ids = [str(uuid.uuid4()) for _ in doc_list]

    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-ada-002"
    )
    
    db_path = "./fresh_vectordb" 
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
    
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(
        name="documents",
        embedding_function=openai_ef
    )
    
    collection.add(
        documents=doc_list,
        ids=ids
    )
    
    return collection

collection = initialize_database()
def chat(message, history):
    try:
        print(f"Received query: {message}")
        
        results = collection.query(
            query_texts=[message],
            n_results=3
        )
        
        retrieved_docs = results["documents"][0]
        context = "\n".join(retrieved_docs)
        
        print(f"Retrieved {len(retrieved_docs)} context chunks")
        if retrieved_docs:
            print(f"First chunk: {retrieved_docs[0][:100]}...")
        
        system_prompt = (
            "You are a question-answering assistant. "
            "Answer ONLY using the provided context. "
            "If the answer is not in the context, say 'I don't know'. "
            "Do NOT use outside knowledge."
        )
        
        user_prompt = f"Context:\n{context}\n\nQuestion: {message}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ]
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.1
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return "Sorry, I encountered an error processing your request."

if __name__ == "__main__":
    print("Starting Gradio interface...")
    gr.ChatInterface(chat, type="messages").launch()

