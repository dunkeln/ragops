import marimo

__generated_with = "0.19.4"
app = marimo.App(width="columns", layout_file="layouts/charts.grid.json")


@app.cell(column=0)
def _():
    import marimo as mo
    from pathlib import Path
    import polars as pl
    import altair as alt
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
    eval_dir = Path(__file__).resolve().parents[1] / "bucket" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    return alt, eval_dir, header, mo, nav, pl


@app.cell
def _(eval_dir, mo, pl):
    def eval_file_explorer():
        return mo.ui.file_browser(initial_path=eval_dir, restrict_navigation=True)

    def load_eval(path):
        if not path or not path.exists():
            return pl.DataFrame()
        return pl.read_ndjson(path)

    files = sorted(eval_dir.glob("eval_items_*.jsonl"))
    labels = [f.name for f in files]
    options = {label: f for label, f in zip(labels, files)}
    file_picker = mo.ui.dropdown(
        options=options,
        label="Eval file",
        value=options.get(labels[-1]) if labels else None,
    )

    explorer = eval_file_explorer()
    df = load_eval(file_picker.value)
    return df, explorer, file_picker


@app.cell
def _(alt, df, file_picker, mo):
    if df.is_empty():
        mo.md("Select an eval file from the dropdown to render charts.")
        return
    file_picker

    chart_hit = (
        alt.Chart(df.to_pandas())
        .mark_bar()
        .encode(
            x=alt.X("hit_at_k:Q", bin=alt.Bin(maxbins=2), title="Hit@k"),
            y=alt.Y("count()", title="Count"),
        )
        .properties(title="Hit@k Distribution")
    )

    chart_mrr = (
        alt.Chart(df.to_pandas())
        .mark_bar()
        .encode(
            x=alt.X("mrr:Q", bin=alt.Bin(maxbins=10), title="MRR"),
            y=alt.Y("count()", title="Count"),
        )
        .properties(title="MRR Distribution")
    )

    mo.vstack([chart_hit, chart_mrr])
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
