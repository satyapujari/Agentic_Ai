from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()   

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template="write a detailed report on the following topic: {topic}",
    input_variables=["topic"]
)

# 2nd prompt -> concise summary
template2 = PromptTemplate(
    template="write a 5 line summary on the following text: /n {text}",
    input_variables=["text"]
)

prompt1 = template1.invoke({"topic": "Climate Change"})   
result = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result.content})
final_result = model.invoke(prompt2)

print("Final Summary:", final_result.content)






