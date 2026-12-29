from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence   

import os 

load_dotenv()

AI_MODEL = os.getenv("AI_MODEL")
BASE_URL = os.getenv("BASE_URL")

prompt1 = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

model = ChatOllama(
    model=AI_MODEL,
    base_url=BASE_URL
)

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke - {text}',
    input_variables=['text']
)

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
# chain = prompt1 | model | parser | prompt2 | model | parser  # this is handy way to write runnable_sequence , also called as LCEL

print(chain.invoke({'topic':'AI'}))