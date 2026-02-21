import os
import sys
from agentic_rag.agent import SimpleAgent


def main():
    if len(sys.argv) < 2:
        print("Usage: python agentic_rag/run_agent.py \"your question\"")
        return
    q = sys.argv[1]
    base = os.path.join(os.path.dirname(__file__), '..')
    index_path = os.path.join(base, 'data', 'vectors.json')
    agent = SimpleAgent(index_path)
    out = agent.handle(q)
    print("--- TOOL USED ---")
    print(out['tool'])
    print("--- TOOL OUTPUT ---")
    print(out['tool_output'])
    print("--- FINAL ANSWER ---")
    print(out['answer'])


if __name__ == '__main__':
    main()
