# trajsig

I split 6,055 public coding-agent runs into recurring "behavior signatures" and checked which ones go with actually fixing the bug.

## Why I built this

My research uses NMF (non-negative matrix factorization) to pull mutational signatures out of tumor genomes. A tumor's mutations are a mix of a few underlying processes, and NMF finds those processes and how much each one contributed. An AI coding agent's run looked like the same kind of problem to me: a long list of actions that is probably a mix of a few habits, like "search then open a file" or "run the same command again". I wanted to see if the same math would find those habits, and whether any of them tell you a run is going well.

## What it does

1. Reads 6,055 open-source coding-agent runs from the public SWE-Gym dataset. Each run is an agent (gpt-4o or Claude 3.5 Sonnet) trying to fix a real GitHub issue, with a label for whether the fix passed the hidden tests.
2. Turns every tool call into one of 16 action types (view a file, edit, run a script that crashed, search, repeat the exact previous call, finish, and so on).
3. Counts action-to-action transitions for each run. That gives 272 "contexts", like the 96 mutation contexts in genomics.
4. Runs NMF on those counts to find 8 signatures, and picks the number of signatures by bootstrap stability.
5. Checks which signatures go with success two ways: a classifier that is cross-validated by task, and a within-task comparison of resolved vs failed runs of the same issue.
6. Writes a static report to `site/index.html`.

## Results

All numbers come from `results/results.json`, written by `scripts/run_all.py`.

- 8.1% of runs (491 of 6,055) resolved their issue. 39% produced no patch at all.
- **Stuck loops.** 9.3% of all 106,882 actions were an exact repeat of the call right before. 71% of runs that produced no patch had 3 or more identical calls in a row, vs 8% of resolved runs. Only 12% of no-patch runs ever called "finish", so most of them ran out of steps.
- **Search beats scrolling.** On the 131 tasks that had both a resolved and a failed run, the "search, then open" signature was 19.0% of a resolved run's activity vs 10.5% for a failed run of the same task (higher in 61% of tasks, Wilcoxon p = 2e-6). "Reading file after file" and "stuck repeating" were lower in resolved runs.
- **Prediction.** Among runs with a patch, run length alone gives AUROC 0.686. Adding the 8 signatures gives 0.723 (95% CI 0.695 to 0.749). So the signatures help a little, but length does most of the work. The first 10 actions alone only reach 0.587.
- The agents ran the project's own test suite in 84 of 106,882 actions. They almost always wrote and ran their own reproduce script instead.

## Limitations

- These runs are from late 2024 (CodeAct agent v2.1, 30 or 50 step limits). Newer agents and models may behave differently.
- Everything here is correlation. A run might search more because it already understood the bug, not the other way around.
- Some repeated calls may come from the environment giving back unhelpful output, not only from the model.
- Actions are sorted by simple rules (for example, a command containing "pytest" counts as running tests). Some commands will be misfiled.
- Every k from 2 to 8 passed the stability check, so the rule picked k = 8, the top of the range. A different range could pick a different k.
- I ran this on a laptop. I did not run any agents myself; I only analyzed runs that were already published.

## How to run it

```
pip install -r requirements.txt
python -m pytest -q
# download the three parquet files (~300 MB) from
# https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories into data/raw/
python scripts/run_all.py      # about 1.5 minutes on a laptop
python scripts/build_report.py # writes site/index.html
```

## Data and privacy

The input is a public dataset on Hugging Face (SWE-Gym/OpenHands-Sampled-Trajectories). The raw data is not committed to this repo. No API keys are needed and nothing is sent anywhere.
