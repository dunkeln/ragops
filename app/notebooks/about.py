import marimo

__generated_with = "0.19.4"
app = marimo.App(width="columns", layout_file="layouts/about.grid.json")


@app.cell
def _():
    import marimo as mo

    try:
        from app.ui import nav, header
    except ModuleNotFoundError:
        import importlib.util
        from pathlib import Path

        ui_path = Path(__file__).resolve().parents[1] / "ui.py"
        spec = importlib.util.spec_from_file_location("app.ui", ui_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        nav = module.nav
        header = module.header
    return header, mo, nav


@app.cell
def _(header):
    header()
    return


@app.cell
def _(nav):
    nav()
    return


@app.cell
def _(mo):
    mo.md("""
    👋 Hi — I’m Prateek

    I built ragops as both a learning project and a practical tool for a problem I kept running into while working with Retrieval-Augmented Generation (RAG) systems.

    Like many ML/AI engineers, I started with notebooks, scripts, and ad-hoc pipelines: one file for ingestion, another for retrieval, another for evaluation, and yet another for visualization. Over time, this became messy, brittle, and hard to reproduce. I realized that the real challenge wasn’t just “making RAG work” — it was operating RAG systems responsibly, repeatably, and transparently.

    That’s where ragops comes from.

    ⸻

    🎯 Why I built this

    The core motivation behind ragops was to create a unified control plane for RAG evaluation — a single interface where I could:
    	•	Ingest documents (PDFs, Markdown, etc.)
    	•	Build and inspect retrieval indices
    	•	Generate and score evaluation queries
    	•	Analyze retrieval quality and failure modes
    	•	Export artifacts for later analysis
    	•	Keep everything reproducible and private

    Instead of juggling multiple notebooks, dashboards, and scripts, I wanted one place where I could reason about the entire lifecycle of a RAG system.

    ⸻

    🧠 What ragops is

    At a high level, ragops is:
    	•	A Marimo-based interactive app that serves as a RAG evaluation console
    	•	A lightweight, portable “briefcase” for running experiments
    	•	A tool designed around reproducibility, observability, and developer experience
    	•	A sandbox for exploring real-world RAG challenges: chunking, retrieval quality, scoring, and cost

    It is not meant to be a production chatbot. Instead, it’s a meta-tool for understanding, evaluating, and improving RAG systems.

    ⸻

    🏗️ How I think about RAG (and why this matters)

    Through building this project, I’ve developed a much deeper intuition for:
    	•	How chunking strategies affect retrieval
    	•	Why hybrid search (semantic + BM25) is often necessary
    	•	How evaluation metrics like recall@k, MRR, and faithfulness actually behave in practice
    	•	Why observability over chunks and scores is critical
    	•	How infrastructure (storage, deployment, and privacy) shapes real-world ML systems

    ragops is my attempt to formalize these lessons into something concrete.

    ⸻

    🚀 What I hope others get from this

    If you’re an ML engineer, researcher, or tooling enthusiast, I hope ragops:
    	•	Gives you a clear mental model of how RAG systems work end-to-end
    	•	Shows the importance of evaluation beyond just “does the model answer?”
    	•	Encourages you to think about UX and infra, not just algorithms
    	•	Serves as a starting point for your own internal RAG tooling

    ⸻

    📬 Want to connect?

    If you’re interested in RAG, MLOps, AI tooling, or just want to chat about this project, feel free to reach out.

    — Prateek
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
