from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama 
import requests
from dotenv import load_dotenv
import os 

load_dotenv()
EMB_MODEL = os.getenv("EMB_MODEL")
AI_MODEL  = os.getenv("AI_MODEL")
BASE_URL =  os.getenv("BASE_URL")

# tool create

@tool
def multiply(a: int, b: int) -> int:
  """Given 2 numbers a and b this tool returns their product"""
  return a * b

llm = ChatOllama(model=AI_MODEL, base_url = BASE_URL)

llm_with_tools = llm.bind_tools([multiply])

query = HumanMessage('can you multiply 3 with 1000')

messages = [query]

# print(messages)

result = llm_with_tools.invoke(messages)

messages.append(result)

print(messages)


print()
print()

tool_result = multiply.invoke(result.tool_calls[0])
# append tool result
messages.append(tool_result) 

print ( llm_with_tools.invoke(messages).content )