from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from  sklearn.metrics.pairwise import cosine_similarity
import numpy as np 

load_dotenv()

embedding = OllamaEmbeddings(model="nomic-embed-text", dimensions=300)
documents = [
    "The capital of India is Delhi",
    "The capital of MP is Bhopal",
    "Paris is the capital of France"
]

query = 'who is Delhi? '

doc_embeddings = embedding.embed_documents(documents)

query_embeddings = embedding.embed_query(query)

scores = cosine_similarity([query_embeddings], doc_embeddings)[0]

# grab the last tuple & unpack into index, score
index, score = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

print(query)
print(documents[index])
print("similarity score is : ", score)