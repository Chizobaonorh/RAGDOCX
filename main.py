import os
from dotenv import load_dotenv
import openai
from openai import OpenAI
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from docx import Document
import gradio as gr
import uuid

load_dotenv()
api_key=os.getenv("OPENAI_API_KEY")

doc_list = []
doc = Document("./docs/abstract.docx")

for para in doc.paragraphs:
    if para.text != "":
        doc_list.append(para.text)

ids = [str(uuid.uuid4()) for _ in doc_list]

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key = api_key,
    model_name = "text-embedding-3-small"
)

vectors = openai_ef(doc_list)
chroma_client = chromadb.PersistentClient(path="./vectordb")
collection = chroma_client.get_or_create_collection("documents")

collection.upsert(
    documents=doc_list,
    ids=ids,
    embeddings=vectors
)


def chat(message, history):
    query_embedding = openai_ef(message)
    results = collection.query(
        query_embeddings = query_embedding,
        n_results = 3
    )

    retrieved_docs = results["documents"][0]
    context = "\n".join(retrieved_docs)

    messages = [{"role": "system", "content": f"You are a helpful assistant, use the provided context to answer correctly, answer questions strictly based on content from the {collection} database and {doc_list} file."}, 
    {"role": "system", "content": f"Context:\n{context}"},
    *history,
    {"role": "user", "content": message}]
    

    response = openai.chat.completions.create(
        model = "gpt-4o-mini",
        messages = messages
    )

    return response.choices[0].message.content

gr.chatInterface(chat, type="messages").launch()


