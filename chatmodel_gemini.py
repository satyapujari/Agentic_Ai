from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro") #temperature=0.7, max_completions_tokens=5
response = model.invoke("What is the capital of India?")
print(response.content)


