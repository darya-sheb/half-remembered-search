"""Run the saved analyses in local Jupyter kernels and preserve their outputs."""
import os
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[1]
    for key, folder in (("MPLCONFIGDIR", "mpl"), ("IPYTHONDIR", "ipython"),
                        ("JUPYTER_RUNTIME_DIR", "jupyter")):
        target = repo / "storage/analysis" / folder
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    import nbformat
    from nbclient import NotebookClient
    for name in ("06_max_df_analysis.ipynb", "07_corpus_representativeness.ipynb",
                 "08_full_corpus_validation.ipynb"):
        path = repo / "notebooks" / name
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=120, kernel_name="python3",
                                resources={"metadata":{"path":str(repo/"notebooks")}})
        client.execute()
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(f"Executed {name}: {sum(c.cell_type == 'code' for c in notebook.cells)} code cells",
              flush=True)


if __name__ == "__main__":
    main()
