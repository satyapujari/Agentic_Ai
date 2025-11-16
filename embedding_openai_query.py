from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

vector = embeddings.embed_query("Delhi is the capital of India")

print(str(vector))

print(len(vector))  # Uncomment to see the length of the embedding vector