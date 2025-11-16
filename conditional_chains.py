from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()
model = ChatOpenAI()
parser = StrOutputParser()


class Feedback(BaseModel):
    sentiment: Literal["Positive", "Negetive"] = Field(
        ..., description="The classification of the feedback as either positive or negetive"
    )

parser2= PydanticOutputParser[Feedback](pydantic_object=Feedback)



prompt1 = PromptTemplate(
    template=
    "classify the following feedback text into positive or negetive :\n {feedback} \n {format_instruction}",
    input_variables=["feedback"],
    partial_variables={"format_instruction": parser2.get_format_instructions()}
)
positivePrompt = PromptTemplate(
    template="Generate a thank you message for the positive feedback:\n {feedback}",
    input_variables=["feedback"]
)
negetivePrompt = PromptTemplate(
    template="Generate an apology message for the negetive feedback and offer assistance:\n {feedback}",
    input_variables=["feedback"]    
)

classification_chain = prompt1 | model | parser2

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "Positive", positivePrompt | model | parser ),     
    (lambda x: x.sentiment == "Negetive", negetivePrompt | model | parser),
    RunnableLambda(lambda x: "Could Not find Sentiment")  # default case
)

chain = classification_chain | branch_chain

#result = chain.invoke({"feedback": "The product quality is excellent and I am very satisfied with my purchase."})

#print("Final Response:", result)

chain.get_graph().print_ascii()

    




