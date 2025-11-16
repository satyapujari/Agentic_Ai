from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)

documents = [
    "Virat Kohli is a famous Indian Cricketer known for his aggressive batting and leadership",
    "Sachin Tendulkar is regarded as one of the greatest batsmen in the history of cricket.",
    "M.S. Dhoni is a former captain of the Indian cricket team and is known for his calm demeanor.",
    "Rohit Sharma is known for his elegant batting style and holds the record for the double century in ODIs.",
    "Jasprit Bumrah is a fast bowler known for his unique bowling action" 
]

query = "Who is Bumrah?"

doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)
similarities = cosine_similarity([query_embedding], doc_embeddings)
#print("Similarity Scores:", similarities)
print("Query: ", query)
most_similar_idx = np.argmax(similarities)
print("Most Similar Document:", documents[most_similar_idx])



