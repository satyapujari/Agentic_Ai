from pydantic import BaseModel, Field
from typing import Optional

class Movie(BaseModel):
    name: str 
    year: int 
    budget: Optional[float] = Field(default=None, description="Budget in million USD")
    rating: Optional[float] = Field(default=None, gt=0, lt=10, description="Rating out of 10")

movie = {'name': 'Inception', 'year': '2010', 'budget': '160', 'rating': 8.5 }
movie = Movie(**movie)
movie_dict = dict(movie)
print(movie_dict)
movie_json = movie.model_dump_json()
print(movie_json)