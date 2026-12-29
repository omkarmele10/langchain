from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser



model = ChatOllama(
    model="qwen3:1.7b",
    base_url="http://localhost:11434"
)

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions() }
)

chain = template | model | parser 

result  = chain.invoke({'topic':'black hole'})

print(result)
