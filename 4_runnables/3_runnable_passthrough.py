from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence , RunnableParallel,  RunnablePassthrough

import os 

load_dotenv()

AI_MODEL = os.getenv("AI_MODEL")
BASE_URL = os.getenv("BASE_URL")


model = ChatOllama(
    model=AI_MODEL,
    base_url=BASE_URL
)

prompt1 = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)


parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke - {text}',
    input_variables=['text']
)

joke_gen_chain = prompt1 | model | parser

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(), # take input & produce output as it is
    'explanation': prompt2 | model | parser
})

final_chain = joke_gen_chain | parallel_chain

print(final_chain.invoke({'topic':'cricket'}))