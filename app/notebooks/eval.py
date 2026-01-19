import marimo

__generated_with = "0.19.4"
app = marimo.App(width="columns", layout_file="layouts/eval.grid.json")


@app.cell(column=0)
def _():
    import marimo as mo
    from pathlib import Path
    import polars as pl
    import polars.selectors as cs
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
    from ragops import load_env, logger
    from ragops.contracts import EvalGen
    from ragops.core.bench.main import generate_eval_items, score_eval_items
    from ragops.core.index import build_index, load_index
    from ragops.core.ingest import ingest_path
    from langchain_openai import ChatOpenAI
    data_dir = Path(__file__).resolve().parents[1] / "bucket" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index_dir = Path(__file__).resolve().parents[1] / "bucket" / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = Path(__file__).resolve().parents[1] / "bucket" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    return (
        ChatOpenAI,
        EvalGen,
        build_index,
        cs,
        data_dir,
        eval_dir,
        generate_eval_items,
        header,
        index_dir,
        ingest_path,
        load_env,
        load_index,
        logger,
        mo,
        nav,
        pl,
        score_eval_items,
    )


@app.cell
def _(mo):
    docs_state = mo.state(None)
    index_state = mo.state(None)
    eval_items_state = mo.state(None)
    eval_results_state = mo.state(None)
    refresh_state = mo.state(0)
    n_input = mo.ui.number(value=10, step=1, label="evals (n)")
    k_input = mo.ui.number(value=10, step=1, label="top-k (k)")
    return (
        docs_state,
        eval_items_state,
        eval_results_state,
        index_state,
        k_input,
        n_input,
        refresh_state,
    )


@app.cell
def _(
    ChatOpenAI,
    EvalGen,
    build_index,
    data_dir,
    docs_state,
    eval_dir,
    eval_items_state,
    eval_results_state,
    generate_eval_items,
    index_dir,
    index_state,
    ingest_path,
    k_input,
    load_env,
    load_index,
    logger,
    mo,
    n_input,
    refresh_state,
    score_eval_items,
):
    def ingest_workflow(_):
        logger.info("ui_ingest_start", extra={"path": data_dir.as_posix()})
        docs = ingest_path(data_dir)
        build_index(docs, index_dir)
        docs_state[1](docs)
        index_state[1](None)
        refresh_state[1](refresh_state[0]() + 1)
        logger.info(
            "ui_ingest_done",
            extra={"documents": len(docs), "index_dir": index_dir.as_posix()},
        )

    def generate_eval_workflow(_):
        load_env()
        logger.info("ui_eval_items_start", extra={"index_dir": index_dir.as_posix()})
        index = load_index(index_dir)
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
        structured_llm = llm.with_structured_output(EvalGen)

        def llm_generate(prompt: str) -> EvalGen:
            return structured_llm.invoke(prompt)

        docs = docs_state[0]() or []
        eval_items = generate_eval_items(docs, llm_generate, n=int(n_input.value))
        index_state[1](index)
        eval_items_state[1](eval_items)
        refresh_state[1](refresh_state[0]() + 1)
        logger.info("ui_eval_items_done", extra={"items": len(eval_items)})

    def score_workflow(_):
        eval_results = []
        eval_items = eval_items_state[0]() or []
        index = index_state[0]()
        if not index:
            return
        if not eval_items:
            return
        logger.info("ui_score_start", extra={"k": int(k_input.value)})
        eval_results = score_eval_items(index, eval_items, k=int(k_input.value))
        eval_results_state[1](eval_results)
        refresh_state[1](refresh_state[0]() + 1)
        logger.info("ui_score_done", extra={"results": len(eval_results)})

    def dump_eval_workflow(_):
        eval_items = eval_items_state[0]() or []
        if not eval_items:
            return
        from datetime import datetime

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = eval_dir / f"eval_items_{timestamp}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in eval_items:
                f.write(item.model_dump_json() + "\n")
        refresh_state[1](refresh_state[0]() + 1)
        logger.info("ui_eval_dumped", extra={"path": out_path.as_posix(), "items": len(eval_items)})

    ingest_button = mo.ui.button(
        label=f"{mo.icon('lucide:package')} Ingest",
        kind="neutral",
        on_click=ingest_workflow,
    )
    eval_button = mo.ui.button(
        label=f"{mo.icon('lucide:beaker')} Evaluate",
        kind="info",
        on_click=generate_eval_workflow,
    )
    score_button = mo.ui.button(
        label=f"{mo.icon('lucide:line-chart')} Benchmark",
        kind="warn",
        on_click=score_workflow,
    )

    dump_eval_button = mo.ui.button(
        label=f"{mo.icon('lucide:save')} Export",
        kind="neutral",
        on_click=dump_eval_workflow,
    )

    show_button = mo.ui.run_button(
        label=f"{mo.icon('lucide:table')} show",
        kind="success",
    )
    return (
        dump_eval_button,
        eval_button,
        ingest_button,
        score_button,
        show_button,
    )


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
def _(k_input, mo, n_input):
    mo.vstack([n_input, k_input], justify="start")
    return


@app.cell
def _(data_dir, mo):
    def data_explorer():
        return mo.ui.file_browser(initial_path=data_dir, restrict_navigation=True)

    data_explorer()
    return


@app.cell
def _(show_button):
    show_button
    return


@app.cell
def _(cs, eval_results_state, mo, pl, show_button):
    evals_df = pl.DataFrame()
    retrievals_df = pl.DataFrame()

    if show_button.value:
        results = eval_results_state[0]() or []

        if results:
            evals_df = (
                pl.from_dicts([r.model_dump() for r in results])
                  .unnest("item")
                  .with_row_index("id", 1)
            )

            retrievals_df = (
                evals_df
                  .select(["id", "retrievals"])
                  .explode("retrievals")
                  .unnest("retrievals")
                  .unnest("scores")
                  .with_columns(cs.float().round(2))
            )

    # render
    mo.md("### no evaluations yet 🧐").center() if not show_button.value else mo.vstack([
                mo.md("### Evaluations").center(),
                mo.ui.table(evals_df),
                mo.md("### RAG Retrievals").center(),
                mo.ui.table(retrievals_df),
            ])
    return


@app.cell
def _(
    dump_eval_button,
    eval_button,
    ingest_button,
    mo,
    score_button,
    show_button,
):
    mo.md("""
    <!-- Load Fira Code font -->
    <link
      href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;600&display=swap"
      rel="stylesheet"
    />

    <div style="
      display: flex;
      align-items: center;
      gap: 8px;
      font-family: 'Fira Code', monospace;
      font-size: 13px;
    ">

      <!-- 1 -->
      <div style="display:flex; flex-direction:column; align-items:center; gap:6px;">
        <div>{ingest_button}</div>
      </div>

      <!-- Arrow -->
      <div style="display:flex; align-items:center;">
        <span style="font-size: 20px;">→</span>
      </div>

      <!-- 1.5: Pick Evals & Top-k -->
      <div style="
        display: flex;
        flex-direction: column;
        align-items: center;
        font-family: 'Fira Code', monospace;
      ">
        <div style="font-weight: 600; color: #333;">
          (Pick #evals &amp; top-k)
        </div>
      </div>

      <!-- Arrow -->
      <div style="display:flex; align-items:center;">
        <span style="font-size: 20px;">→</span>
      </div>

      <!-- 2 -->
      <div style="display:flex; flex-direction:column; align-items:center; gap:6px;">
        <div>{eval_button}</div>
      </div>

      <!-- Arrow -->
      <div style="display:flex; align-items:center;">
        <span style="font-size: 20px;">→</span>
      </div>

      <!-- 3 -->
          <div style="
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 4px;
                padding: 6px;
                background: #ffe6f0;
                border: 2px dashed black;
                border-radius: 10px;
                min-width: 70px;
              "
            >
              <div>{score_button}</div>
              <span style="font-size: 20px;">↓</span>
              <div style="font-weight:bold;">check tables...</div>
            </div>

      <!-- Arrow -->
      <div style="display:flex; align-items:center;">
        <span style="font-size: 20px;">→</span>
      </div>

      <!-- 4 -->
      <div style="display:flex; flex-direction:column; align-items:center; gap:6px;">
        <div>{dump_eval_button}</div>
      </div>

    </div>
    """).batch(
        ingest_button=ingest_button,
        eval_button=eval_button,
        score_button=score_button,
        dump_eval_button=dump_eval_button,
        show_button=show_button
    )
    return


@app.cell
def _(eval_results_state):
    eval_results_state[0]()
    return


@app.cell
def _(eval_results_state):
    eval_results_state
    return


@app.cell
def _(mo):
    trigger_btn = mo.ui.run_button(label="Run")
    trigger_btn
    return (trigger_btn,)


@app.cell
def _(mo, trigger_btn):
    mo.vstack([
        mo.md("1"),
        mo.md("1"),
        mo.md("1"),
        mo.md("1"),
        mo.md("1"),
    ]) if not trigger_btn.value else mo.md("oops")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
