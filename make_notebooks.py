import nbformat as nbf
from nbclient import NotebookClient

setup = """import sys, json; sys.path.insert(0, '..')
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Image, display
from src.dataset import load_config, load_data
from src.features import build_features, select_sensors
cfg = load_config(); train, test = load_data(cfg)
meta = json.load(open('../models/model_metadata.json'))"""
books = {
    "1.0-data-understanding": ["print(train.shape, test.shape); train.head()", "train.dtypes",
        "train.describe().T", "print(train.isna().sum().sum(), train.duplicated(['unit','cycle']).sum())",
        "train.nunique().sort_values()"],
    "2.0-exploratory-data-analysis": [
        "train.label.value_counts().plot.bar(title='Class balance'); plt.show()",
        "train.groupby('unit').cycle.max().hist(); plt.title('Engine life (cycles)'); plt.show()",
        "train[train.unit==1].set_index('cycle')[meta['sensors']].plot(subplots=True, layout=(7,2), figsize=(12,14)); plt.show()",
        "train[['s2','s4','s11','s12']].plot.box(subplots=True, figsize=(10,4)); plt.show()",
        "s=train[train.unit==1].set_index('cycle').s11\ns.plot(alpha=.5); s.rolling(15,min_periods=1).mean().plot(title='Noise reduction: causal rolling mean'); plt.show()"],
    "3.0-feature-engineering": [
        "X = build_features(train, meta['sensors'], meta['windows'], meta['lags']); print(X.shape); X.head()",
        "display(Image('../reports/figures/correlation.png'))"],
    "4.0-model-development": [
        "pd.DataFrame({n: {k: r[k] for k in ('cv_pr_auc','val_pr_auc','warning_threshold','alert_threshold','params')} for n, r in meta['results'].items()}).T"],
    "5.0-model-evaluation": ["pd.DataFrame(meta['test_metrics']).T", "meta['early_warning']"] + [
        f"display(Image('../reports/figures/{n}.png'))" for n in
        ("confusion_matrix", "precision_recall", "feature_importance", "shap_summary")],
}
for name, cells in books.items():
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(f"# {name}")] +
                             [nbf.v4.new_code_cell(c) for c in [setup] + cells])
    NotebookClient(nb, timeout=200, kernel_name="python3",
                   resources={"metadata": {"path": "notebooks"}}).execute()
    nbf.write(nb, f"notebooks/{name}.ipynb")
    print("ok", name)
