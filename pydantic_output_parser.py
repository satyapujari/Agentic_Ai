from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os
import json
from typing import List

load_dotenv()   

llm = HuggingFaceEndpoint(
    #repo_id="meta-llama/Llama-3.2-1B-Instruct",
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    #repo_id="google/gemma-2b",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)

class Movie(BaseModel):
    title: str = Field(..., description="Name of the movie")
    budget: float = Field(..., description="Budget of the movie in million USD")
    year: int = Field(..., description="Year the movie was released")

class MoviesList(BaseModel):
    movies: List[Movie] = Field(..., description="List of Marvel movies")

parser = PydanticOutputParser(pydantic_object=  MoviesList)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template=(
        "Give the title, budget , and release year of any five Marvel movie.Do NOT include explanations, extra text, or schema definitions.\n"
        "{format_instructions}"
    ),
    input_variables=[],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

prompt = template1.invoke({})

#print("Prompt:", prompt)

result = model.invoke(prompt)

final_result = parser.parse(result.content)

#json_str = json.dumps(final_result, indent=4)
#print(json_str)

print(final_result)

#print(type(final_result))






