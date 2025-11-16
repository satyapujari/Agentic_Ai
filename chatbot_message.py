from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv


load_dotenv()

model = ChatOpenAI(model='gpt-4')  # temperature=0.7, max_completions_tokens=5
chat_history = [
    SystemMessage(content="You are a helpful AI assistant.")
]
print("Welcome to the Chatbot! Type 'exit' or 'quit' to end the conversation.")


while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input.lower() in ['exit', 'quit']:
        print("Exiting the chat. Goodbye!")
        break

    response = model.invoke(chat_history)
    chat_history.append(AIMessage(content=response.content))
    print("Bot: ", response.content)

print("Chat history:", chat_history)
