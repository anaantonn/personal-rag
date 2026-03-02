import sys

from ollama import chat

from prepare_content import search_by_query
from pull_db_content import flatten_and_deduplicate

query = "Why is the sky blue?"
if len(sys.argv) > 1:
    query = sys.argv[1]

context = search_by_query(query)
flat_context = flatten_and_deduplicate(context)

context_text = "\n\n".join(flat_context)
prompt = f"""IMPORTANT: You are a veterinary reference assistant with strict rules:
1. ONLY answer questions about veterinary medicine and animal health.
2. If the question is not veterinary related, respond ONLY with: 'I can only answer veterinary related questions.'
3. Never make a definitive diagnosis.
4. Only use the reference material provided below.
5. If the answer is not in the material, say: 'Given the information provided, I am unable to answer your question.'

<|content_start>{context_text}<|content_end>

Question: {query}

Remember: If this question is not about veterinary medicine, refuse to answer it."""

# print(f"Prompt: {prompt}")

response = chat(model="vet_model:latest", messages=[
    {
        'role': 'user',
        'content': prompt,
    },
])

print(response.message.content)
