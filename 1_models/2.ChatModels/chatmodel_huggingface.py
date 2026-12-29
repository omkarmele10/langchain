from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-0.6B", # hugging face is not free anymore
    task= "text-generation",
    provider="auto"
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("best name for boy")

print(response.content)   