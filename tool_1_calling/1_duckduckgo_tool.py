from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities.duckduckgo_search import DuckDuckGoSearchAPIWrapper

search_tool = DuckDuckGoSearchRun(
    api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en")
)
results = search_tool.invoke('top news in india today')

print(results)

print(search_tool.name)
print(search_tool.description)
print(search_tool.args)