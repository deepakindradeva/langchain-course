from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

try:
    models = client.models.list()
    for m in models.data:
        if 'gemini' in m.id:
            print(m.id)
except Exception as e:
    print(f"Error: {e}")
