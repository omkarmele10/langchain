from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

import os

load_dotenv()

AI_MODEL = os.getenv("AI_MODEL")
BASE_URL = os.getenv("BASE_URL")


model = ChatOllama(
    model=AI_MODEL,
    base_url=BASE_URL
)

prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

loader = TextLoader('cricket.txt', encoding='utf-8')

docs = loader.load()

print( f" type is : {type(docs)} \n")

print(len(docs))

print(docs[0].page_content)

print(docs[0].metadata)

chain = prompt | model | parser

print(chain.invoke({'poem':docs[0].page_content}))
