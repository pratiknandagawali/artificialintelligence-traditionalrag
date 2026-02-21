import os
import sys
import openai

try:
    from rag_demo.retriever import get_top_k_context
except Exception:
    # If running as a script, ensure project root is on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from rag_demo.retriever import get_top_k_context

OPENAI_CHAT_MODEL = os.getenv('OPENAI_CHAT_MODEL', 'gpt-3.5-turbo')


def answer_with_context(question: str, index_path: str):
    openai.api_key = os.getenv('OPENAI_API_KEY')
    context, hits = get_top_k_context(question, index_path, k=3)

    system = "You are a helpful assistant. Use the provided context to answer the user's question concisely. If the answer is not in the context, say you don't know and suggest how to find out."
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:" 

    # If MOCK_LLM is set or no API key is available, synthesize a simple mock answer.
    mock_llm = os.getenv('MOCK_LLM', '').lower() in ('1', 'true', 'yes') or not openai.api_key
    if mock_llm:
        # Simple heuristics to answer using retrieved context without calling OpenAI
        ctx_lower = context.lower()
        if 'support' in question.lower() or 'contact' in question.lower():
            # look for email or SLA in context
            for line in context.splitlines():
                if '@' in line or 'support' in line.lower() or 'sla' in line.lower():
                    return line.strip()
            return (hits[0]['text'][:300] + '...') if hits else "I don't know; no relevant docs found."
        # fallback: return a short excerpt from retrieved context
        return (hits[0]['text'][:400] + '...') if hits else "I don't know."

    resp = openai.ChatCompletion.create(
        model=OPENAI_CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=300,
        temperature=0.2,
    )
    return resp['choices'][0]['message']['content'].strip()


def main():
    if len(sys.argv) < 2:
        print("Usage: python rag_demo/rag_query.py \"your question\"")
        sys.exit(1)
    q = sys.argv[1]
    base = os.path.join(os.path.dirname(__file__), '..')
    index_path = os.path.join(base, 'data', 'vectors.json')
    print(answer_with_context(q, index_path))


if __name__ == '__main__':
    main()
