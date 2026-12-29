from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables  import RunnableSequence, RunnableLambda, RunnablePassthrough, RunnableParallel

import os

load_dotenv()

def word_count(text):
    return len(text.split())

AI_MODEL = os.getenv("AI_MODEL")
BASE_URL = os.getenv("BASE_URL")


model = ChatOllama(
    model=AI_MODEL,
    base_url=BASE_URL
)
prompt = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'AI'})

final_result = """{} \n word count - {}""".format(result['joke'], result['word_count'])

print(final_result)