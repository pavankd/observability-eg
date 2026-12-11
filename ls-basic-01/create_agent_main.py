from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage , ToolMessage,SystemMessage
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def sum(a: float, b: float) -> float:
    """add the two numbers and return the result"""
    return a+b

@tool
def get_wather(location:str)-> str:
    """Get the weather at a location."""
    return f"its sunny in {location}"

system_msg = SystemMessage("You are a help assistent and call the tools to get the weather and add numbers")
human_msg=HumanMessage("Hello, how are you? Can you tell me the weather in New York and also add 5 and 10?")
model = init_chat_model("gpt-4.1-mini-2025-04-14")
messages = [human_msg]
tools = [sum, get_wather]
tools_by_name = {tool.name: tool for tool in tools}
#respones = model.invoke(messages)
agent = create_agent(model=model,tools=tools,system_prompt=system_msg)
response = agent.invoke({"messages": messages})
print(response["messages"])

messages.append(response["messages"][1])
ai_tools = response["messages"][1].tool_calls
tool_results = []
for tool_call in ai_tools:
    tool_name = tool_call['name']
    tool_args = tool_call['args']
    print(f"Tool Name: {tool_name}")
    print(f"Tool Input: {tool_args}")

    result = tools_by_name[tool_name].invoke(tool_args)
    print(f"Tool Result: {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call['id']))

final_response = model.invoke( messages)
print(final_response.content)