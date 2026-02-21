import os
import sys

try:
    from rag_demo.retriever import build_index
except Exception:
    # If run as a script (python rag_demo/build_index.py), ensure project root is on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from rag_demo.retriever import build_index


def main():
    base = os.path.dirname(os.path.dirname(__file__))
    docs = os.path.join(base, 'data', 'docs')
    out = os.path.join(base, 'data', 'vectors.json')
    build_index(docs, out)


if __name__ == '__main__':
    main()
