"""One-off diagnostic: lists every model your Groq API key actually has
access to right now. Run this if chat.py's model ID ever 404s."""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

models = client.models.list()
print("Models available to your API key:\n")
for m in models.data:
    print(" -", m.id)
