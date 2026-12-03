# The Sunken Vault

[Presentation](media/The%20Sunken%20Vault.pptx) · [Report PDF](report/sunken-vault.pdf) · [LaTeX source](report/sunken-vault.tex) · [Signal comparison demo](media/Switch%20signal%20comparison.webm) · [Campaign demo](media/Sunken%20Vault%20campaign.webm)

## Summary

A brass diver sees which of two switches opens the hatch, but has to hold down a pressure plate while a mechanical crab presses the switch. The diver can send one of two symbols. Can the agents learn what those symbols mean just from the reward they earn together? In the main experiment, each agent learns its own choices. A built-in pathfinder handles movement to the chosen destination.

Team contributors: [Arman MansoorUl Hassan (@amansoor)](https://github.com/amansoor) and [Humza Hassan (@humzahassan1)](https://github.com/humzahassan1).

## Main findings

Each of the first three teams escaped in **179 of 200 episodes** on 100 unfamiliar layouts, each played with both clues. Reversing the two symbols dropped every team to **0 of 200**. Teams trained separately with the channel disabled scored 93, 1, and 93 escapes.

A signal could also mean something different to a new partner. Among 20 additional teams, eight senders scored **179 of 200** with their own receiver and **0 of 200** with a receiver that read their code backward. Five senders that used the same code as the new receiver kept their **179 of 200** score. [Results by training seed](runs/options/convention_sweep.csv)

## Setup and demo

From the project folder in Windows PowerShell, using Python 3.12:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
& ".\Watch Learned Campaign.cmd"
~~~

The launcher loads saved policies, so you can watch both stages without training. In the vault, the agents use learned signals and destinations with coordinated routes. In the Relay Chamber, a separate policy learned from demonstrations how to collect a fuse, pass it through a grille, and restore power.

To replay the original vault experiment shown on slide 3, run this from the same folder:

~~~powershell
.\.venv\Scripts\python.exe demo.py --controller options --checkpoint runs/options/seed7_comm.json --seed 17000
~~~

## Reproduce the report

The first command reproduces Table 1. The second runs the 20-team experiment for Table 2.

~~~powershell
.\.venv\Scripts\python.exe options_rl.py --out runs/reproduction
.\.venv\Scripts\python.exe convention_sweep.py --out sweep.csv
.\.venv\Scripts\python.exe -m unittest discover
~~~

Rooms are generated from seeds. See the [saved policies and data](runs/options/), [experiment notes](LEARNED.md), [role-learning results](runs/role_coordination/), [PPO credits](ATTRIBUTION.md), and [art credits](assets/vault/ART.md).

## Acknowledgment

We used OpenAI Codex to help write and test code, run and analyze simulations, prepare demo materials, and draft the report.
