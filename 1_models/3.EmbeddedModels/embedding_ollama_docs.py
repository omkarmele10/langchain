from langchain_ollama import OllamaEmbeddings

embedding = OllamaEmbeddings(model= "nomic-embed-text")

documents = [
    "The capital of India is Delhi",
    "The capital of MP is Bhopal",
    "Paris is the capital of France"
]
