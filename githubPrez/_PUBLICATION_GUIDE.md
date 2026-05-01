# Modelfit — GitHub Publication Guide

Instructions to copy each file from githubPrez/ to the right place in the repo
and publish on GitHub.

---

## Step 1 -- Copy files to the repo root

```powershell
$src = "D:\Vibe\modelfit\githubPrez"
$dst = "D:\Vibe\modelfit"

# Root files
Copy-Item "$src\README.md"           "$dst\README.md"           -Force
Copy-Item "$src\CONTRIBUTING.md"     "$dst\CONTRIBUTING.md"     -Force
Copy-Item "$src\CODE_OF_CONDUCT.md"  "$dst\CODE_OF_CONDUCT.md"  -Force
Copy-Item "$src\CHANGELOG.md"        "$dst\CHANGELOG.md"        -Force
Copy-Item "$src\SECURITY.md"         "$dst\SECURITY.md"         -Force
Copy-Item "$src\LICENSE"             "$dst\LICENSE"             -Force

# GitHub templates
New-Item -ItemType Directory -Force "$dst\.github\ISSUE_TEMPLATE" | Out-Null
New-Item -ItemType Directory -Force "$dst\.github\workflows"      | Out-Null

Copy-Item "$src\.github\ISSUE_TEMPLATE\bug_report.md"      "$dst\.github\ISSUE_TEMPLATE\bug_report.md"      -Force
Copy-Item "$src\.github\ISSUE_TEMPLATE\feature_request.md" "$dst\.github\ISSUE_TEMPLATE\feature_request.md" -Force
Copy-Item "$src\.github\PULL_REQUEST_TEMPLATE.md"          "$dst\.github\PULL_REQUEST_TEMPLATE.md"          -Force
Copy-Item "$src\.github\workflows\tests.yml"               "$dst\.github\workflows\tests.yml"               -Force

Write-Host "All files copied." -ForegroundColor Green
```

---

## Step 2 -- Init git and first commit

```powershell
cd D:\Vibe\modelfit

git init
git add .
git commit -m "feat: Modelfit v1.0.0 -- initial release

- detect/ : hardware, Ollama, model catalog
- benchmark/ : 18 prompts, runner V2 with GPU safety
- recommender/ : scoring + FAST/QUALITY/CODING
- cli.py : 5 commands (novice/expert/single/report/contribute)
- reporter.py : JSON + self-contained HTML
- 188 tests passing
- Community profile seed #001 (Quadro M2000M, GPU_MID)"
```

---

## Step 3 -- Create repo on GitHub

1. Go to https://github.com/new
2. Repository name: `modelfit`
3. Description: `Stop guessing. Start measuring. — LLM benchmark for your actual hardware.`
4. Public
5. Do NOT initialize with README (we already have one)
6. Click "Create repository"

---

## Step 4 -- Push

```powershell
git remote add origin https://github.com/YOUR_USERNAME/modelfit.git
git branch -M main
git push -u origin main
```

---

## Step 5 -- Tag v1.0.0

```powershell
git tag -a v1.0.0 -m "Modelfit v1.0.0 -- initial release"
git push origin v1.0.0
```

---

## Step 6 -- GitHub repo settings (recommended)

After pushing:

1. **About section** (top right of repo page):
   - Description: `Stop guessing. Start measuring.`
   - Website: (leave blank for now, or add docs URL later)
   - Topics: `ollama`, `llm`, `benchmark`, `machine-learning`, `gpu`, `python`, `self-hosted`

2. **Branch protection** (Settings → Branches → Add rule):
   - Branch: `main`
   - Check: "Require status checks to pass" → select `Tests`
   - Check: "Require pull request reviews before merging"

3. **Discussions** (Settings → Features):
   - Enable Discussions (for community Q&A)

4. **Issues templates** are already set via `.github/ISSUE_TEMPLATE/`

---

## Step 7 -- Create a Release on GitHub

1. Go to Releases → "Draft a new release"
2. Tag: `v1.0.0`
3. Title: `Modelfit v1.0.0 — Initial Release`
4. Description: copy from CHANGELOG.md section `[1.0.0]`
5. Publish release

---

## Final repo structure check

```
modelfit/
|-- README.md               Main documentation
|-- CONTRIBUTING.md         How to contribute
|-- CODE_OF_CONDUCT.md      Community standards
|-- CHANGELOG.md            Version history
|-- SECURITY.md             Vulnerability reporting
|-- LICENSE                 MIT
|-- requirements.txt        pytest>=7.0
|-- .gitignore
|-- run.ps1                 Windows launcher
|-- run.sh                  Linux/macOS launcher
|-- cli.py
|-- reporter.py
|-- detect/
|-- benchmark/
|-- recommender/
|-- results/
|   |-- community/          Seed profile #001
|   |-- local/              (gitignored)
|-- tests/                  267 tests, ~90s, stdlib + pytest only
|-- .github/
    |-- ISSUE_TEMPLATE/
    |   |-- bug_report.md
    |   |-- feature_request.md
    |-- PULL_REQUEST_TEMPLATE.md
    |-- workflows/
        |-- tests.yml       CI: 3 OS x 2 Python versions
```
