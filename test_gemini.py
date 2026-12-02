
import os
from dotenv import load_dotenv
from google import genai


load_dotenv()


api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")


client = genai.Client(api_key=api_key)


response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="Explain what a CNN is in two simple sentences."
)


print("Gemini connection successful!")
print("\nGemini response:")
print(response.text)
