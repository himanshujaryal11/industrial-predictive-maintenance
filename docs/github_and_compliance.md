# GitHub steps (PowerShell)

Use your team's repository and branch naming rule. Nothing has been committed for you.

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git clone <TEAM_REPO_URL>
cd <repo-folder>
git switch -c <your-branch>
# copy the project contents into this folder, then review each part before committing it
git add .gitignore requirements.txt LICENSE configs
git commit -m "Initialize project structure and configuration"
git add src/__init__.py src/dataset.py data
git commit -m "Add dataset ingestion and validation"
git add src/features.py tests/conftest.py tests/test_features.py
git commit -m "Add causal feature engineering with tests"
git add src/modeling models
git commit -m "Add training, evaluation and prediction pipeline"
git add api app tests/test_prediction.py
git commit -m "Add API, dashboard and prediction tests"
git add notebooks make_notebooks.py reports docs README.md
git commit -m "Add notebooks, reports and documentation"
git push -u origin <your-branch>
```
These commits are all dated today; do not backdate them.

# Compliance gaps to raise with Axlero
- Any 10-day or 20-day contribution history requirement is not met.
- Dataset is simulated turbofan data, in cycles: no 24-hour warning, no 3/12/24-hour windows, no FFT.
- The requirements PDF was not attached, so compliance is checked only against your written brief.
- Disclose AI assistance if their policy asks for it.
