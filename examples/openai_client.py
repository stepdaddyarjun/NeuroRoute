r"""Use NeuroRoute from any OpenAI client: change base_url, keep your code. (Final Prompt 7)

Start the server first:  .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
On the public demo the API key is the access code; locally any key works. Run:  python examples\openai_client.py
"""
import sys

from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles otherwise crash on characters like a narrow space

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="your-access-code-or-anything-locally")
reply = client.chat.completions.with_raw_response.create(
    model="neuroroute-auto", messages=[{"role": "user", "content": "What is 18% of 2,450?"}])
print(reply.parse().choices[0].message.content)
print({k: v for k, v in reply.headers.items() if k.lower().startswith("x-neuroroute-")})
