from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
from dotenv import load_dotenv
import os

load_dotenv()
model1 = ChatOpenAI()  

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    #repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    #repo_id="google/gemma-2-2b-it",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model2 = ChatHuggingFace(llm=llm)

# generate Text
prompt = PromptTemplate(
    template="Generate detailed text on the following topic:\n {topic}",
    input_variables=["topic"]
)

# 1st prompt -> short note
prompt1 = PromptTemplate(
    template="Generate a short note from the following text:\n {text}",
    input_variables=["text"]
)

# 2nd prompt -> quiz
prompt2 = PromptTemplate(
    template="generate 5 quiz questions from the following text:\n {text}",
    input_variables=["text"]
)

# 3rd prompt -> merged output
prompt3 = PromptTemplate(
    template="From the following notes and quiz, generate a comprehensive study guide with quiz test \n Notes: {notes} \n Quiz Questions: {quiz}",
    input_variables=["notes", "quiz"]
)

parser = StrOutputParser()


parallel_chain = RunnableParallel({
    'notes': prompt1 | model2 | parser,
    'quiz': prompt2 | model2 | parser
})

merged_chain = prompt3 | model2 | parser

chain = prompt | model1 | parser | parallel_chain | merged_chain


final_result = chain.invoke({"topic": "Artificial Intelligence"})

#print("Final Summary:", final_result)
chain.get_graph().print_ascii()





