import os
import json
import openai
from rag_demo.retriever import get_top_k_context

OPENAI_CHAT_MODEL = os.getenv('OPENAI_CHAT_MODEL', 'gpt-3.5-turbo')


class SimpleAgent:
    def __init__(self, index_path: str):
        key = os.getenv('OPENAI_API_KEY')
        openai.api_key = key
        # use mock LLM when explicitly requested or when no API key is available
        self.mock = os.getenv('MOCK_LLM', '').lower() in ('1', 'true', 'yes') or not key
        self.index_path = index_path

    def decide_tool(self, question: str):
        # If in mock mode, use simple heuristics without calling the LLM
        if self.mock:
            ql = question.lower()
            if any(tok in ql for tok in ['calculate', 'sum', 'compute', 'evaluate']):
                return 'CALCULATOR', question
            if any(tok in ql for tok in ['web', 'news', 'google', 'search']):
                return 'WEB', question
            return 'RETRIEVER', question

        # Ask the LLM to pick a tool. Expect a JSON response: {"tool": "RETRIEVER|CALCULATOR|WEB", "input": "..."}
        prompt = (
            "You are an agent that chooses one tool to answer a user question.\n"
            "Tools: RETRIEVER (search internal docs), CALCULATOR (evaluate math), WEB (mock web search).\n"
            "Respond exactly with a JSON object: {\"tool\": <TOOL>, \"input\": <INPUT>}.\n"
            f"Question: {question}\n"
        )
        resp = openai.ChatCompletion.create(
            model=OPENAI_CHAT_MODEL,
            messages=[{"role":"user","content":prompt}],
            temperature=0.0,
            max_tokens=200,
        )
        txt = resp['choices'][0]['message']['content'].strip()
        # try to extract JSON
        try:
            j = json.loads(txt)
            return j.get('tool'), j.get('input')
        except Exception:
            # fallback to heuristics if parsing fails
            ql = question.lower()
            if any(tok in ql for tok in ['calculate', 'sum', 'compute', 'evaluate']):
                return 'CALCULATOR', question
            if any(tok in ql for tok in ['web', 'news', 'google', 'search']):
                return 'WEB', question
            return 'RETRIEVER', question

    def run_tool(self, tool: str, inp: str):
        if tool == 'RETRIEVER':
            ctx, hits = get_top_k_context(inp, self.index_path, k=3)
            return {'tool': 'RETRIEVER', 'result': ctx, 'meta': hits}
        if tool == 'CALCULATOR':
            # very small and careful evaluator
            try:
                allowed = {"__builtins__": {}}
                val = eval(inp, allowed, {})
                return {'tool': 'CALCULATOR', 'result': str(val)}
            except Exception as e:
                return {'tool': 'CALCULATOR', 'result': f'Error evaluating: {e}'}
        if tool == 'WEB':
            # mock web search - in enterprise, replace with real API
            snippet = f"(mock web snippet) Top web result for: {inp} — Acme Corp news: new widget release."
            return {'tool': 'WEB', 'result': snippet}
        return {'tool': 'NONE', 'result': 'No tool executed.'}

    def synthesize(self, question: str, tool_output: dict):
        # Mock synthesis if requested or no API key
        if self.mock:
            tool = tool_output.get('tool')
            result = tool_output.get('result')
            if tool == 'RETRIEVER':
                # try to return a concise answer (look for email/SLA)
                for line in result.splitlines():
                    if '@' in line or 'support' in line.lower() or 'sla' in line.lower():
                        return line.strip()
                return (result[:400] + '...') if result else "I don't know."
            if tool == 'CALCULATOR':
                return str(result)
            if tool == 'WEB':
                return str(result)
            return str(result)

        system = "You are a helpful assistant that must synthesize a final answer given a tool output. Keep it concise."
        user = f"Question: {question}\nToolOutput: {json.dumps(tool_output)}\nProvide a final concise answer."
        resp = openai.ChatCompletion.create(
            model=OPENAI_CHAT_MODEL,
            messages=[{"role":"system","content":system}, {"role":"user","content":user}],
            max_tokens=300,
            temperature=0.2,
        )
        return resp['choices'][0]['message']['content'].strip()

    def handle(self, question: str):
        tool, inp = self.decide_tool(question)
        out = self.run_tool(tool, inp)
        final = self.synthesize(question, out)
        return {"tool": tool, "tool_output": out, "answer": final}
