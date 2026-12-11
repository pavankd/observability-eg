from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool

@tool
def sum(a: float, b: float) -> float:
    """add the two numbers and return the result"""
    return a+b

@tool
def get_wather(location:str)-> str:
    """Get the weather at a location."""
    return f"its sunny in {location}"

llm = init_chat_model("gpt-4.1-mini-2025-04-14")
tools = [sum, get_wather]
tools_by_name = {tool.name: tool for tool in tools}
llm_with_tools=llm.bind_tools(tools)
messages = [
    {"role": "system", "content": "You are a help assistent and call the tools to get the weather and add numbers"},
    {"role": "user", "content": "Hello, how are you? Can you tell me the weather in New York and also add 5 and 10?"},
]

response = llm_with_tools.invoke(messages)
print(response.tool_calls)
messages.append(response)
for tool_call in response.tool_calls:
    tool_name = tool_call['name']
    tool_args = tool_call['args']
    tool_id = tool_call['id']
    print(f"Tool Name: {tool_name}")
    print(f"Tool Input: {tool_args}")
    print(f"Tool Call ID: {tool_id}")
    result = tools_by_name[tool_name].invoke(tool_args)
    messages.append({"role": "tool", "content": str(result), "tool_call_id": tool_call['id']})

final_result = llm_with_tools.invoke(messages)
print(final_result.content)

