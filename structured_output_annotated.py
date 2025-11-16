from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()

model = ChatOpenAI(model='gpt-4')

class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the movie review."]
    sentiment: Annotated[str, "The overall sentiment of the review, e.g., positive, negative, neutral."]

structured_model = model.with_structured_output(Review)

result = structured_model.invoke(
    """The movie was fantastic! I loved the plot and the characters were very well developed. 
    However, the ending was a bit predictable. Overall, I would give it a thumbs up.""")

print("Structured Output:", result)  # result is of type Review
