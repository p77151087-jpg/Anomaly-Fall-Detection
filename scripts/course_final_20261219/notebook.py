"""Build an executed, portable results Notebook. Evidence is a local, verified ZIP."""

import ast
import hashlib
import html
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import nbformat as nb
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from source import HERE, ID, OUT, PACK, QA, ROOT, check, create, save, sha

DEST = ROOT / "notebooks"
FILE = DEST / (ID + ".ipynb")
HTML = DEST / (ID + ".html")


def build():
    doc = nb.v4.new_notebook()
    cells = []
    raw = (HERE / "report.cells").read_text(encoding="utf-8")
    for kind, source in re.findall(
        r"^# %% (text|code)\n(.*?)(?=^# %% |\Z)", raw, flags=re.MULTILINE | re.DOTALL
    ):
        source = source.strip()
        if kind == "code":
            tree = ast.parse(source)
            # The submission can be run independently without project imports.
            allowed = {
                "pathlib",
                "hashlib",
                "zipfile",
                "collections",
                "csv",
                "io",
                "json",
                "math",
                "statistics",
                "html",
                "IPython",
                "matplotlib",
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    check(all(a.name.split(".")[0] in allowed for a in node.names), "import")
                if isinstance(node, ast.ImportFrom):
                    check(node.module.split(".")[0] in allowed, node.module)
            cell = nb.v4.new_code_cell(source)
        else:
            cell = nb.v4.new_markdown_cell(source)
        cell.id = f"urfall-{len(cells):02d}"
        cells.append(cell)
    check(len(cells) == raw.count("# %% "), "split")
    doc.cells = cells
    doc.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "name": "python3",
        "language": "python",
    }
    doc.metadata["course"] = {"evidence_file": PACK, "sha256": sha(DEST / PACK), "model_runs": 0}
    return doc


def execute(doc, folder):
    with tempfile.TemporaryDirectory(dir=OUT / "production", prefix="work-") as wd:
        root = Path(wd)
        spec_dir = root / "kernels" / "local-course"
        spec_dir.mkdir(parents=True)
        save(
            spec_dir / "kernel.json",
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Local Python",
                "language": "python",
            },
        )
        for key in ["JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR", "JUPYTER_CONFIG_DIR"]:
            p = root / key.lower()
            p.mkdir()
            os.environ[key] = str(p)
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["PYTHONUTF8"] = "1"
        km = KernelManager(
            kernel_name="local-course",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root / "kernels")]),
        )
        driver = NotebookClient(
            doc,
            km=km,
            timeout=150,
            startup_timeout=75,
            resources={"metadata": {"path": str(folder)}},
        )
        try:
            driver.execute()
        except Exception:
            if km.has_kernel:
                km.shutdown_kernel(now=True)
            raise
        finally:
            if km.has_kernel:
                km.shutdown_kernel(now=True)
    nb.validate(doc)
    # Consecutive stdout packets may be split at arbitrary kernel flush boundaries.
    # Keep the actual characters and their order intact, including line endings.
    for cell in doc.cells:
        if cell.cell_type != "code":
            continue
        merged = []
        for output in cell.outputs:
            if (
                merged
                and output.output_type == "stream"
                and merged[-1].output_type == "stream"
                and output.name == merged[-1].name
            ):
                merged[-1].text += output.text
            else:
                merged.append(output)
        cell.outputs = merged
    nb.validate(doc)
    return doc


def verify(doc):
    cells = [c for c in doc.cells if c.cell_type == "code"]
    outputs = [o for c in cells for o in c.outputs]
    check([c.execution_count for c in cells] == list(range(1, len(cells) + 1)), "execution")
    check(
        all(o.output_type != "error" and o.get("name") != "stderr" for o in outputs),
        str([o.get("text", "")[:120] for o in outputs if o.get("name") == "stderr"]),
    )
    check(all(c.outputs for c in cells), "empty")
    n = sum("image/png" in o.get("data", {}) or "image/jpeg" in o.get("data", {}) for o in outputs)
    check(n == 7, n)
    h = hashlib.sha256(json.dumps(outputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "code_cells": len(cells),
        "total_cells": len(doc.cells),
        "outputs": len(outputs),
        "embedded_figures": n,
        "errors": 0,
        "output_digest": h,
    }


def export(doc):
    head = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>從正常活動學習跌倒偵測｜UR-FALL</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f8f3;font:17px/1.8 "Microsoft JhengHei",system-ui,sans-serif;color:#152e40}
main,header>div{max-width:1110px;margin:auto;padding:0 32px}header{background:#0c1d2e;color:white;padding:52px 0 45px}
header h1{font-size:clamp(29px,4.3vw,51px);line-height:1.35;margin:8px 0 19px}header p{max-width:860px;color:#d5e4e9}
header small{color:#6aecc6;letter-spacing:.06em;font-size:16px}nav{display:flex;gap:19px;flex-wrap:wrap}
nav a{color:#ffda99;font-weight:700;text-underline-offset:5px}
h2{margin:44px 0 18px;font-size:28px;border-top:1px solid #ccdadb;padding-top:26px;line-height:1.5;color:#00584f}
article{margin:17px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 Consolas,"Microsoft JhengHei",monospace}
section{margin:16px 0 20px}section pre{padding:14px 18px;background:#edf1f0;border-left:4px solid #9aadaf}
table{background:white;min-width:640px;font-variant-numeric:tabular-nums}tr:nth-child(even){background:#edf3f0}
th,td{min-width:76px}td:first-child{font-weight:700}img{display:block;width:100%;height:auto;margin:18px auto}
details{margin-top:18px;background:#e9efee;padding:7px 16px;color:#284859;border-radius:6px}
summary{cursor:pointer;font-size:14px}main>p{margin:16px 0}footer{border-top:1px solid #acbfbe;padding:36px 0;margin-top:48px}
a{color:#036758}strong{color:#9d3415}header strong{color:#87ead0}
@media(max-width:650px){main,header>div{padding:0 17px}body{font-size:16px}h2{font-size:23px}header{padding:30px 0}}
@media print{body{background:white;font-size:11pt}header{background:none;color:#172c3a;padding:0}header p,header small,header strong{color:#142e40}summary,nav,details{display:none}img,tr,h2{break-inside:avoid}h2{break-after:avoid}table{min-width:0}}
</style></head><body><header id="top"><div>"""
    bits = [head]
    titles = []
    for idx, c in enumerate(doc.cells):
        if c.cell_type == "markdown":
            for paragraph in c.source.split("\n\n"):
                s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(paragraph))
                if s.startswith("## "):
                    title = s[3:]
                    bits.append(f'<h2 id="ch{title[:2]}">{title}</h2>')
                elif s.startswith("# "):
                    bits.append(f"<h1>{s[2:]}</h1>")
                elif s.startswith("<strong>UR-FALL"):
                    bits.append(f"<small>{s}</small>")
                else:
                    bits.append(f"<p>{s}</p>")
            if idx == 0:
                bits.append(
                    '<nav><a href="#ch02">訓練曲線</a><a href="#ch05">正式成績</a><a href="#ch07">漏報</a><a href="#ch08">下蹲誤報</a><a href="#ch10">逐片判定</a><a href="#ch12">重現範圍</a></nav></div></header><main>'
                )
        else:
            bits.append(
                f"<details><summary>檢視程式碼　[{c.execution_count:02}]</summary><pre>{html.escape(c.source)}</pre></details>"
            )
            for o in c.outputs:
                content = o.get("data", {})
                if "text/html" in content:
                    bits.append("<section>" + content["text/html"] + "</section>")
                elif o.output_type == "stream":
                    bits.append("<section><pre>" + html.escape(o.text) + "</pre></section>")
                else:
                    mime = next(t for t in ("image/png", "image/jpeg") if t in content)
                    alt = [
                        "正常訓練與驗證誤差",
                        "驗證集 fall-19",
                        "驗證集 adl-35",
                        "原測試集混淆矩陣",
                        "測試集 fall-27",
                        "測試集 adl-14 誤報",
                        "跌倒和下蹲的 K3 相對門檻曲線",
                    ][len(titles)]
                    titles.append(alt)
                    bits.append(f'<img alt="{alt}" src="data:{mime};base64,{content[mime]}">')
    bits.append(
        '<footer><a href="#top">回到開頭</a>　·　UR-FALL　/　2026.12.19</footer></main></body></html>'
    )
    return "\n".join(bits)


def main():
    check(not FILE.exists() and not HTML.exists(), "Existing Notebook")
    doc = execute(build(), DEST)
    report = verify(doc)
    print("Executed", report, flush=True)
    rendered = export(doc)
    serialized = nb.writes(doc, version=4)
    with tempfile.TemporaryDirectory(dir=OUT / "production", prefix="clean-") as temp:
        folder = Path(temp)
        create(folder / PACK, (DEST / PACK).read_bytes())
        create(folder / FILE.name, serialized)
        doc2 = nb.read(folder / FILE.name, as_version=4)
        for c in doc2.cells:
            if c.cell_type == "code":
                c.outputs = []
                c.execution_count = None
        second = verify(execute(doc2, folder))
        if second != report:
            changed = [
                (i, [list(o.get("data", {})) for o in c.get("outputs", [])])
                for i, (c, d) in enumerate(zip(doc.cells, doc2.cells, strict=True))
                if c.get("outputs") != d.get("outputs")
            ]
            raise ValueError((second, changed))
        print("Clean copy rerun", second, flush=True)
    create(FILE, serialized)
    create(HTML, rendered)
    save(
        QA / "notebook-verification.json",
        {
            **report,
            "fresh_kernels": 2,
            "isolated_rerun_equal": True,
            "python_version": sys.version,
            "hashes": {p.name: sha(p) for p in (FILE, HTML, DEST / PACK)},
        },
    )


if __name__ == "__main__":
    main()
