from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
import shutil, os 

load_dotenv()
EMB_MODEL = os.getenv("EMB_MODEL")

# --- Clear old data ---
if os.path.exists('my_collection'):
    shutil.rmtree('my_collection') 
    # shutil : shell utility
    # rmtree : parmanently remove directory tree
    
def print_result(results):
    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)  

# Step 1: Your source documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

# Step 2: Initialize embedding model
embedding_model = OllamaEmbeddings(model=EMB_MODEL)

# Step 3: Create Chroma vector store in memory
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="my_collection"
)
# Step 4: Convert vectorstore into a retriever, wrap vector store into a VectorStoreRetriever(langchain runnable)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

query = "What is Chroma used for?"
results = retriever.invoke(query)

print_result(results)
    
#  it do the same as above, but returns doc. directly without retriever wraper but previous approach is easily comapatible with chains 
results = vectorstore.similarity_search(query, k=2)

print_result(results)
