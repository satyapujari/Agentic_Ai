from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-4')

json_schema = {
    "title": "Review",
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "A brief summary of the movie review."
        },
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative", "neutral"],
            "description": "The overall sentiment of the review, e.g., positive, negative, neutral."
        }
    },
    "required": ["summary", "sentiment"]
}

structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke(
    """The movie was fantastic! I loved the plot and the characters were very well developed. 
    However, the ending was a bit predictable. Overall, I would give it a thumbs up.""")

print("Structured Output:", result)  # result is of type Review