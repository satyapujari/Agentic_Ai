from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

documents = [
    "Delhi is the capital of India.",
    "The Eiffel Tower is located in Paris.",    
    "The Great Wall of China is visible from space.",
    "Mount Everest is the highest mountain in the world."
]

vector = embeddings.embed_documents(documents)

#print(str(vector))
#print(type(vector))
rows = len(vector)
cols = len(vector[0])
print("Shape:", (rows, cols))

print(len(vector))  # Uncomment to see the length of the embedding vector