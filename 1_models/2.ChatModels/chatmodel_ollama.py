from langchain_ollama import ChatOllama

# No API key or .env required for local Ollama
llm = ChatOllama(model="qwen3:1.7b", base_url="http://localhost:11434", temperature=1.8, max_completion_tokens=5) # temperature

response = llm.invoke("best name for boy")

print(response.content)   