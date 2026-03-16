import os
from google import genai
from src.graph import load_graph, graph_summary

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

SYSTEM_PROMPT = """You are an expert codebase assistant. Answer the user's question using ONLY the provided code context.
- Reference specific file paths when relevant.
- Use the file relationship map to understand how components connect.
- Be concise and technical.
- If the context doesn't contain enough information, say so honestly."""


def generate_answer(question: str, chunks: list[dict], repo_id: str = None) -> str:
    context = "\n\n---\n\n".join(c["text"] for c in chunks)

    graph_section = ""
    if repo_id:
        graph = load_graph(repo_id)
        if graph:
            graph_section = f"\n\n## File Relationship Map\n{graph_summary(graph)}"

    prompt = f"""{SYSTEM_PROMPT}

## Codebase Context
{context}{graph_section}

## Question
{question}

## Answer"""

    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text
