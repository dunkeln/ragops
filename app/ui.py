import marimo as mo


def header():
    return mo.md(
        """
<div style="font-family: 'Lato', monospace; font-size: 48px; font-weight: 900; letter-spacing: -1px;">
  ragops
</div>
        """
    ).center()


def nav():
    return mo.nav_menu(
        {
            "/home": f"{mo.icon('lucide:home')} Home",
            "/evals": f"{mo.icon('lucide:flask-conical')} Evals",
            "/charts": f"{mo.icon('lucide:bar-chart-3')} Charts",
            "/about": f"{mo.icon('lucide:smile')} Who?What?",
        },
        orientation="vertical"
    )
