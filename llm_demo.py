from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(model='gpt-3.5-turbo-instruct') #gpt-3.5-turbo
result = llm.invoke("What is capital oif India? ")

print(result)
