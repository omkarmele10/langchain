from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import shutil, os

# --- Clear old data ---
if os.path.exists('my_chroma_db'):
    shutil.rmtree('my_chroma_db')
    
# Create LangChain documents for IPL players
doc1 = Document(
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
        metadata={"team": "Royal Challengers Bangalore"}
    )
doc2 = Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians"}
    )
doc3 = Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings"}
    )
doc4 = Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians"}
    )
doc5 = Document(
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings"}
    )

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    persist_directory='my_chroma_db',
    collection_name='sample'
)

# add documents
vector_store.add_documents(docs)

# view documents
print(vector_store.get(include=['embeddings','documents', 'metadatas']), end="\n\n")

# search documents
print(vector_store.similarity_search(
    query='Who among these are a bowler?',
    k=2
), end="\n\n")

# search with similarity score
print(vector_store.similarity_search_with_score(
    query='Who among these are a bowler?',
    k=2
), end="\n\n")

# meta-data filtering
print(vector_store.similarity_search_with_score(
    query="",
    filter={"team": "Chennai Super Kings"}
), end="\n\n")

# --- Update (using DYNAMIC ID) ---
result = vector_store.get(include=['metadatas'])
kohli_id = [rid for rid, meta in zip(result['ids'], result['metadatas']) if meta['team'] == 'Royal Challengers Bangalore'][0]

updated_doc1 = Document(
    page_content="Virat Kohli, the former captain of Royal Challengers Bangalore (RCB), is renowned for his aggressive leadership and consistent batting performances. He holds the record for the most runs in IPL history.",
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.update_document(document_id=kohli_id, document=updated_doc1)
print("\n--- After update ---")
print(vector_store.get(ids=[kohli_id], include=['documents']))

# --- Delete (using DYNAMIC ID) ---
vector_store.delete(ids=[kohli_id])
print("\n--- After delete ---")
print(vector_store.get(include=['documents']))