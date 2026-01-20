from fastapi import FastAPI
import marimo as mo
from ragops import ROOT

APP_DIR = ROOT / "app"
PAGES_DIR = APP_DIR / "notebooks"

registry = {
    "": APP_DIR / "home.py",
    "/home": APP_DIR / "home.py",
    "/evals": PAGES_DIR / "eval.py",
    "/charts": PAGES_DIR / "charts.py",
    "/about": PAGES_DIR / "about.py",
}


def build_marimo_asgi(registry_map: dict[str, object]):
    server = mo.create_asgi_app()
    for route, path in registry_map.items():
        server = server.with_app(path=route, root=path)
    return server.build()


app = FastAPI(title="app", version="0.1.0")
app.mount("/", build_marimo_asgi(registry))
