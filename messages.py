from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-4')  # temperature=0.7, max_completions_tokens=5

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the capital of India?")
]

response = model.invoke(messages)
print("Bot: ", response.content)
messages.append(AIMessage(content=response.content))

print("Chat history:", messages)


