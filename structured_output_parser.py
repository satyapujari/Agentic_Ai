from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv
import os
import json

load_dotenv()   

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    #repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    #repo_id="google/gemma-2b",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name="fact1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact3", description="Fact 3 about the topic")
]
parser = StructuredOutputParser.from_response_schemas(schema)


# 1st prompt -> detailed report
template1 = PromptTemplate(
    template="give 3 facts about {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

prompt = template1.invoke({"topic": "moon"})

print("Prompt:", prompt)

result = model.invoke(prompt)

final_result = parser.parse(result.content)

json_str = json.dumps(final_result, indent=4)
print(json_str)

print(type(final_result))






