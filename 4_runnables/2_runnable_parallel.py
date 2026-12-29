from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence , RunnableParallel

import os 

load_dotenv()

AI_MODEL = os.getenv("AI_MODEL")
BASE_URL = os.getenv("BASE_URL")

prompt1 = PromptTemplate(
    template='Generate a tweet about {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template='Generate a Linkedin post about {topic}',
    input_variables=['topic']
)

model = ChatOllama(
    model=AI_MODEL,
    base_url=BASE_URL
)

parser = StrOutputParser()


parallel_chain = RunnableParallel({
    'tweet': prompt1 | model | parser, # sequenc runnable
    'linkedin': prompt2 | model | parser
})

result = parallel_chain.invoke({'topic':'AI'})

print(result['tweet'])
print(result['linkedin'])