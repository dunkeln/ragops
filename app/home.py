import marimo

__generated_with = "0.19.4"
app = marimo.App(width="columns", layout_file="layouts/home.grid.json")


@app.cell(column=0)
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    try:
        from app.ui import nav, header
    except ModuleNotFoundError:
        import importlib.util
        from pathlib import Path

        ui_path = Path(__file__).resolve().parents[0] / "ui.py"
        spec = importlib.util.spec_from_file_location("app.ui", ui_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        nav = module.nav
        header = module.header
    return header, nav


@app.cell
def _(mo):
    mo.md("""
    A lightweight RAG benchmarking playground for ingestion, indexing, and evaluation.
    Use the navigation above to explore evals or return here for project context.
    """)
    return


@app.cell
def _():
    return


@app.cell(column=1)
def _(header):
    header()
    return


@app.cell
def _(nav):
    nav()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
