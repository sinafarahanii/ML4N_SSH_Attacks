# ML4N — Group Project 6: SSH Shell Attack Sessions

## Setup
1. Create a virtual environment and install dependencies:
   ```bash
   git clone https://github.com/sinafarahanii/ML4N_SSH_Attacks.git
   cd ML4N_SSH_attacks
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Place `ssh_attacks.parquet` at `data/raw/ssh_attacks.parquet`.
3. Run any Section 1 script from the repository root:
   ```bash
   python -m src.sec1.temporal_and_honeypot
   ```

## Team Git Workflow (Section 1)

Everyone works in their own branch off `master`, edits only their assigned script(s), pushes to GitHub, and opens a Pull Request (PR) for the manager to review and merge.

### Branch Naming Convention
Use lowercase, hyphen-separated branch names with your name and task:
- **Sina (Task 2, `src/sec1/temporal_and_honeypot.py`):** `sec1-sina-t2-temporal`
- **Member 2 (Task 1, `src/sec1/lengths_and_labels.py`):** `sec1-<name2>-t1-lengths-labels`
- **Member 3 (Task 3 + Task 5, `src/sec1/shell_tokenization.py`):** `sec1-<name3>-t3-t5-tokenization-templates`
- **Member 4 (Task 4 + Task 5, `src/sec1/representations.py` & `src/sec1/near_duplicate_templates.py`):** `sec1-<name4>-t4-t5-representations-templates`

### Step-by-Step Commands

1. **Start from the latest `master` and create your branch:**
   ```bash
   git checkout master
   git pull origin master
   git checkout -b sec1-<your-name>-tX-<short-topic>
   ```

2. **Work on your assigned file(s) and run your script from the repo root:**
   ```bash
   python -m src.sec1.<script_name_without_py>
   ```
   - Save charts to `figures/sec1/` and summary tables/outputs to `data/processed/`.
     - Do **not** edit `src/config.py` or `src/data_loader.py` directly on a task branch—if you need a shared helper, ask Sina so it can be added cleanly to `master`.

3. **Stage, commit, and push your branch:**
   ```bash
   git status
   git add src/sec1/<your_script>.py figures/sec1_eda/<your_plot>.png
   git commit -m "sec1(tX): add <brief description of change>"
   git push -u origin sec1-<your-name>-tX-<short-topic>
   ```

4. **Open a Pull Request on GitHub:**
   - Open a PR from your branch into `master`.
   - Include a short summary of what you implemented, key findings, and any plots/outputs generated.
   - Wait for review and merge from Sina.

5. **Sync `master` after PRs are merged (and delete old local branches if desired):**
   ```bash
   git checkout master
   git pull origin master
   git branch -d sec1-<your-name>-tX-<short-topic>
   ```

### PR Review Checklist
- Script runs cleanly without syntax errors or hardcoded local paths (`C:\...` or `/Users/...`).
- Uses `src/data_loader.py` and `src/config.py` instead of re-implementing loading or label parsing.
- No large data files, virtual environments, or `__pycache__` artifacts are committed.