from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-4')

class Review(BaseModel):
    summary: str = Field(description="A brief summary of the movie review.")
    sentiment: str = Field(description="The overall sentiment of the review, e.g., positive, negative, neutral.")

structured_model = model.with_structured_output(Review)

result = structured_model.invoke(
    """The movie was fantastic! I loved the plot and the characters were very well developed. 
    However, the ending was a bit predictable. Overall, I would give it a thumbs up.""")

print("Structured Output:", result)  # result is of type Review