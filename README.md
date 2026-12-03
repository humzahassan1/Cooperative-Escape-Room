# The Sunken Vault

[Presentation](media/The%20Sunken%20Vault.pptx) · [Report PDF](report/sunken-vault.pdf) · [LaTeX source](report/sunken-vault.tex) · [Signal comparison demo](media/Switch%20signal%20comparison.webm) · [Campaign demo](media/Sunken%20Vault%20campaign.webm)

## Summary

Two agents must work together to escape. One sees which switch opens the hatch and sends its partner a symbol. We tested what the receiver learned by reversing the signals and pairing agents from different teams.

Team contributors: [Arman MansoorUl Hassan (@amansoor)](https://github.com/amansoor) and [Humza Hassan (@humzahassan1)](https://github.com/humzahassan1).

## Setup and demo

From the project folder in Windows PowerShell, using Python 3.12:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
& ".\Watch Learned Campaign.cmd"
~~~

## Reproduce the report

The first command reproduces Table 1. The second runs the 20-team experiment for Table 2.

~~~powershell
.\.venv\Scripts\python.exe options_rl.py --out runs/reproduction
.\.venv\Scripts\python.exe convention_sweep.py --out sweep.csv
.\.venv\Scripts\python.exe -m unittest discover
~~~

Rooms are generated from seeds. See the [saved policies and data](runs/options/), [experiment notes](LEARNED.md), [role-learning results](HANDOFF.md), [PPO credits](ATTRIBUTION.md), and [art credits](assets/vault/ART.md).

## Acknowledgment

We used OpenAI Codex to help write and test code, run and analyze simulations, prepare demo materials, and draft the report.
