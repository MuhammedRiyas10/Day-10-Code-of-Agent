
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# 1. Create Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 2. Create a tool
@tool
def calculator(expression: str) -> str:
    """Calculate a simple mathematical expression."""
    return str(eval(expression))

# 3. Add memory
memory = InMemorySaver()

# 4. Create AI Agent
agent = create_agent(
    model=llm,
    tools=[calculator],
    checkpointer=memory
)

# 5. Run the agent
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
