# Problem 2: Write a Python script: take a user question, classify it as `factual`, `opinion`, or `math`, and return a response. Share code on GitHub. Bonus: How would you add API/LLM support?

from pydantic import BaseModel, Field
from typing_extensions import Literal
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

class ModelSchema(BaseModel):
    classificiation : Literal["factual", "opinion", "math"] = Field(description="Classification of user query into three categories")
    response: str = Field(description="Answer for user query")


llm = ChatGroq(model="llama-3.3-70b-versatile")
llm_for_classification = llm.with_structured_output(ModelSchema)

print(llm_for_classification.invoke("What is 2 + 2"))
print(llm_for_classification.invoke("Who is the president of France?"))
print(llm_for_classification.invoke("Do you think electric cars are better than petrol cars?"))
print(llm_for_classification.invoke("What is the capital of Japan?"))
print(llm_for_classification.invoke("Is pineapple on pizza a good idea?"))
print(llm_for_classification.invoke("Calculate the square root of 144."))
