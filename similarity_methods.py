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
print("\nSimilarity Scores:", similarities[0])

# Method 1: Original np.argmax
idx1 = np.argmax(similarities)
print("\nMethod 1 (np.argmax):", idx1)

# Method 2: Using list and max
idx2 = similarities[0].tolist().index(max(similarities[0]))
print("Method 2 (list.index(max())):", idx2)

# Method 3: Using enumerate
idx3 = max(enumerate(similarities[0]), key=lambda x: x[1])[0]
print("Method 3 (enumerate with max):", idx3)

# Method 4: Using np.where
idx4 = np.where(similarities[0] == np.max(similarities[0]))[0][0]
print("Method 4 (np.where):", idx4)

print("\nMost Similar Document:", documents[idx1])  # All methods should give same result