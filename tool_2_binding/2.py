from langchain_core.tools import InjectedToolArg, tool
from typing import Annotated
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import requests
import os

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL")
GEMINI_KEY = os.getenv("GEMINI_KEY")


@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    Fetches the currency conversion factor between two currencies.
    """
    url = f"https://api.frankfurter.dev/v2/rate/{base_currency}/{target_currency}"

    response = requests.get(url)
    response.raise_for_status()

    return response.json()["rate"]


@tool
def convert(
    base_currency_value: float,
    conversion_rate: Annotated[float, InjectedToolArg]
) -> float:
    """
    Converts an amount using the given conversion rate.
    """
    return base_currency_value * conversion_rate


llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_KEY
)

llm_with_tools = llm.bind_tools([get_conversion_factor, convert])

messages = [
    HumanMessage(
        content="What is the conversion factor between INR and USD, and convert 10 INR to USD. Use the get_conversion_factor tool first, then use the convert tool."
    )
]

ai_message = llm_with_tools.invoke(messages)

messages.append(ai_message)

print("Tool calls:", ai_message.tool_calls)

conversion_rate = None

# Execute get_conversion_factor first
for tool_call in ai_message.tool_calls:
    if tool_call["name"] == "get_conversion_factor":
        tool_message1 = get_conversion_factor.invoke(tool_call)
        conversion_rate = float(tool_message1.content)
        messages.append(tool_message1)

# Execute convert after fetching the rate
for tool_call in ai_message.tool_calls:
    if tool_call["name"] == "convert":
        tool_call["args"]["conversion_rate"] = conversion_rate
        tool_message2 = convert.invoke(tool_call)
        messages.append(tool_message2)

# Get final response from Gemini
final_response = llm_with_tools.invoke(messages)

print(final_response.content)
