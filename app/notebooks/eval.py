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
    from ragops.core.bench.main import generate_eval_items, run_ragas_benchmark, score_eval_items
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
        run_ragas_benchmark,
        score_eval_items,
    )


@app.cell
def _(mo):
    docs_state = mo.state(None)
    index_state = mo.state(None)
    eval_items_state = mo.state(None)
    eval_results_state = mo.state(None)
    ragas_state = mo.state(None)
    n_input = mo.ui.text(value="10")
    k_input = mo.ui.text(value="10")
    chunk_size_ip = mo.ui.text(value="1000")
    chunk_overlap_ip = mo.ui.text(value="150")
    return (
        chunk_overlap_ip,
        chunk_size_ip,
        docs_state,
        eval_items_state,
        eval_results_state,
        index_state,
        k_input,
        n_input,
        ragas_state,
    )


@app.cell
def _(
    ChatOpenAI,
    EvalGen,
    build_index,
    chunk_overlap_ip,
    chunk_size_ip,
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
    ragas_state,
    run_ragas_benchmark,
    score_eval_items,
):
    def ingest_workflow(_):
        logger.info("ui_ingest_start", extra={"path": data_dir.as_posix()})
        chunk_size = int(chunk_size_ip.value)
        chunk_overlap = int(chunk_overlap_ip.value)
        docs = ingest_path(data_dir, chunks=chunk_size, overlap=chunk_overlap)
        build_index(docs, index_dir)
        docs_state[1](docs)
        index_state[1](None)
        logger.info(
            "ui_ingest_done",
            extra={
                "documents": len(docs),
                "index_dir": index_dir.as_posix(),
                "chunk_size": chunk_size,
                "chunk overlap": chunk_overlap,
            }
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
        logger.info("ui_score_done", extra={"results": len(eval_results)})

    def ragas_workflow(_):
        eval_results = eval_results_state[0]() or []
        if not eval_results:
            return
        logger.info("ui_ragas_start", extra={"items": len(eval_results)})
        try:
            ragas = run_ragas_benchmark(eval_results, max_contexts=int(k_input.value))
        except ImportError as exc:
            ragas_state[1]({"error": str(exc)})
            logger.info("ui_ragas_missing", extra={"error": str(exc)})
            return
        ragas_state[1](ragas)
        logger.info("ui_ragas_done", extra={"metrics": ragas.metrics})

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
    ragas_button = mo.ui.button(
        label=f"{mo.icon('lucide:chart-area')} Ragas",
        kind="info",
        on_click=ragas_workflow,
    )

    dump_eval_button = mo.ui.button(
        label=f"{mo.icon('lucide:save')} Export",
        kind="neutral",
        on_click=dump_eval_workflow,
    )

    show_button = mo.ui.run_button(
        label=f"{mo.icon('lucide:table')} build",
        kind="success",
    )
    return (
        dump_eval_button,
        eval_button,
        ingest_button,
        ragas_button,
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
def _(chunk_overlap_ip, chunk_size_ip, mo):
    chunk_settings=mo.md(r"""
    **chunks & overlaps**   

    chunks → {chunks}   
    overlap → {overlaps}
    """).batch(
        chunks=chunk_size_ip,
        overlaps=chunk_overlap_ip
    )
    return (chunk_settings,)


@app.cell
def _(k_input, mo, n_input):
    eval_settings = mo.md(r"""
    **retrievals & #evaluations**

    \#evals → {n}  
    top@k → {k}
    """).batch(
        n=n_input,
        k=k_input,
    )
    return (eval_settings,)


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
def _(cs, eval_results_state, mo, pl, ragas_state, show_button):
    evals_df = pl.DataFrame()
    retrievals_df = pl.DataFrame()
    ragas_summary_df = pl.DataFrame()
    ragas_scores_df = pl.DataFrame()
    ragas_error = None

    if show_button.value:
        results = eval_results_state[0]() or []
        ragas = ragas_state[0]() or None

        if results:
            evals_df = (
                pl.from_dicts([r.model_dump() for r in results])
                  .unnest("item")
                  .with_row_index("id", 1)
            )

            retrievals_df = (
                evals_df
                  .select(["id", "retrievals", "chunk_uid"])
                  .explode("retrievals")
                  .unnest("retrievals")
                  .unnest("scores")
                  .with_columns(cs.float().round(2))
                .drop(["doc"])
            )

            evals_df = evals_df.drop(["retrievals", "quote", "source" ])

        if ragas:
            if isinstance(ragas, dict) and ragas.get("error"):
                ragas_error = ragas["error"]
            else:
                ragas_summary_df = pl.from_dicts([ragas.metrics]) if ragas.metrics else pl.DataFrame()
                if ragas.samples:
                    ragas_rows = []
                    for sample in ragas.samples:
                        row = {
                            "question": sample.sample.question,
                            "source": sample.sample.source,
                            "chunk_uid": sample.sample.chunk_uid,
                        }
                        row.update(sample.metrics)
                        ragas_rows.append(row)
                    ragas_scores_df = pl.from_dicts(ragas_rows)

    # render
    mo.md("### no evaluations yet 🧐").center() if not show_button.value else mo.carousel([
                mo.vstack([
                    mo.md("### Evaluations").center(),
                    mo.ui.table(evals_df),
                ]),
                mo.vstack([
                    mo.md("### RAG Retrievals").center(),
                    mo.ui.table(retrievals_df),
                ]),
                mo.vstack([
                    mo.md("### Ragas Summary").center(),
                    mo.ui.table(ragas_summary_df),
                ]),
                mo.vstack([
                    mo.md("### Ragas Samples").center(),
                    mo.ui.table(ragas_scores_df),
                    mo.md(f"Ragas error: {ragas_error}") if ragas_error else mo.md(""),
                ])
            ])
    return


@app.cell
def _(
    chunk_settings,
    dump_eval_button,
    eval_button,
    eval_settings,
    ingest_button,
    mo,
    ragas_button,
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
      <!-- 0 -->
      <div style="display:flex; flex-direction:column; align-items:center; gap:6px; border: 2px dashed black; padding: 6px; border-radius: 10px;">
        <div>{chunk_settings}</div>
      </div>

      <!-- Arrow -->
      <div style="display:flex; align-items:center;">
        <span style="font-size: 20px;">→</span>
      </div>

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
        border: 2px dashed black;
        padding: 6px;
        border-radius: 10px;
      ">
        <div style="font-weight: 600; color: #333;">
          <div>{eval_settings}</div>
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

      <!-- 3.5 -->
      <div style="display:flex; flex-direction:column; align-items:center; gap:6px;">
        <div>{ragas_button}</div>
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
        chunk_settings=chunk_settings,
        ingest_button=ingest_button,
        eval_settings=eval_settings,
        eval_button=eval_button,
        score_button=score_button,
        ragas_button=ragas_button,
        dump_eval_button=dump_eval_button,
        show_button=show_button
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
