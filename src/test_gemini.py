import os
from dotenv import load_dotenv
from google import genai

# Load the API key from the .env file
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Show which "flash" models are available to us
print("Available models:")
for m in client.models.list():
    if "flash" in m.name:
        print("  ", m.name)

# 2. Send a short test request
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Write one short sentence about container ships.",
)
print("\nGemini says:", response.text)