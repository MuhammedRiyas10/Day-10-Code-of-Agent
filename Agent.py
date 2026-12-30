
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")
@tool
def calculator(expression: str) -> str:
    """Calculate a simple mathematical expression."""
    return str(eval(expression))

memory = InMemorySaver()
agent = create_agent(
    model=llm,
    tools=[calculator],
    checkpointer=memory
)

config = {"configurable": {"thread_id": "user_1"}}

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config=config
    )

    print("AI:", response["messages"][-1].content)
