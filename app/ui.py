import marimo as mo


def header():
    return mo.md(
        """
<div style="font-family: 'Fira Code', monospace; font-size: 48px; font-weight: 800; letter-spacing: -1px;">
  RAGOps
</div>
        """
    ).center()


def nav():
    return mo.nav_menu(
        {
            "/home": f"{mo.icon('lucide:home')} Home",
            "/evals": f"{mo.icon('lucide:flask-conical')} Evals",
            "/charts": f"{mo.icon('lucide:bar-chart-3')} Charts",
        },
        orientation="vertical"
    )
