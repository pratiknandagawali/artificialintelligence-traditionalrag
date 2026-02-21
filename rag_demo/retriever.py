import os
import json
import numpy as np
import hashlib
import openai

OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def _init_openai():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        # try to load a local .env file in the project root (simple parser)
        project_root = os.path.dirname(os.path.dirname(__file__))
        env_path = os.path.join(project_root, '.env')
        if os.path.exists(env_path):
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    os.environ[k.strip()] = v.strip()
            key = os.getenv('OPENAI_API_KEY')
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set. Copy .env.example to .env and set your key, or set the OPENAI_API_KEY environment variable.")
    openai.api_key = key


def embed_text(text: str):
    _init_openai()
    # support a mock embedding mode for offline demos / quota issues
    if os.getenv('MOCK_EMBED', '').lower() in ('1', 'true', 'yes'):
        # deterministic pseudo-embedding using a hash seed
        seed = int(hashlib.sha256(text.encode('utf-8')).hexdigest()[:16], 16) % (2**32)
        rng = np.random.RandomState(seed)
        return rng.normal(size=1536)
    resp = openai.Embedding.create(model=OPENAI_EMBED_MODEL, input=text)
    return np.array(resp["data"][0]["embedding"])


def build_index(docs_folder: str, out_path: str):
    index = []
    for fname in os.listdir(docs_folder):
        if not fname.endswith('.txt'):
            continue
        p = os.path.join(docs_folder, fname)
        with open(p, 'r', encoding='utf-8') as f:
            txt = f.read().strip()
        emb = embed_text(txt).tolist()
        index.append({"id": fname, "text": txt, "embedding": emb})
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"Index built with {len(index)} docs -> {out_path}")


def load_index(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        index = json.load(f)
    # convert embeddings to numpy
    for item in index:
        item['embedding'] = np.array(item['embedding'])
    return index


def cosine_similarity(a: np.ndarray, b: np.ndarray):
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def top_k(query: str, index_path: str, k: int = 3):
    _init_openai()
    index = load_index(index_path)
    q_emb = embed_text(query)
    scores = []
    for item in index:
        scores.append((item, cosine_similarity(q_emb, item['embedding'])))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [ {"id": it[0]["id"], "text": it[0]["text"], "score": it[1]} for it in scores[:k] ]


def get_top_k_context(query: str, index_path: str, k: int = 3):
    hits = top_k(query, index_path, k)
    # join retrieved docs into a single context
    ctx = "\n\n---\n\n".join([f"[{h['id']}] {h['text']}" for h in hits])
    return ctx, hits
