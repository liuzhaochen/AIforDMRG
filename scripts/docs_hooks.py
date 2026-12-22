from pathlib import Path


# Render the authoritative benchmark report in the site without copying its tables.
def on_page_markdown(markdown, *, page, config, files):
    if page.file.src_uri != "benchmarks.md":
        return markdown
    root = Path(__file__).resolve().parents[1]
    report = (root / "benchmark" / "RESULTS.md").read_text(encoding="utf-8")
    repo = config.repo_url.rstrip("/") + "/blob/main/"
    return (
        report.replace("](../scripts/build.sh)", "](" + repo + "scripts/build.sh)")
        .replace("](data/two_site_results.json)", "](" + repo + "benchmark/data/two_site_results.json)")
        .replace("](README.md)", "](" + repo + "benchmark/README.md)")
    )
