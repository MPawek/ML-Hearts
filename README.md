# How Observation Representations Affect Reinforcement Learning in Hearts

**A multi-agent reinforcement-learning research capstone | Python · TensorFlow/Keras · PettingZoo · Gymnasium**

This project investigates a specific question in sequential decision-making under imperfect information: **does giving a reinforcement-learning agent more information about earlier plays or opponents help it play Hearts more effectively?**

I developed a turn-based Hearts simulation and actor–critic learning system, then compared four observation representations under a shared training and evaluation procedure. The central result was that a compact representation of completed-trick history and trick context (M1) performed better than a current-state-only baseline (M0), while two larger opponent-specific representations did not further improve average penalty scores in these experiments.

> **Scope of this repository:** Python implementation and experimental code. The IEEE research paper, proposal assignments, final presentation, and other non-code capstone deliverables are provided separately in the academic portfolio submission.

## Research question

How does the information encoded in an observation vector affect the performance of an actor–critic reinforcement-learning agent in Hearts, especially when historical card information and opponent-specific inferences are introduced?

Hearts is a useful test environment because four players compete over thirteen tricks while each player has only partial knowledge of the cards held by the others. Information becomes available as cards are revealed, but each player simultaneously has fewer choices as the hand progresses.

## Experimental models

All four models use the same general actor–critic learning architecture and training approach. The primary intended experimental difference is **what the agent can observe**.

| Model | Observation size | Information provided |
|:--|--:|:--|
| **M0 — Baseline** | 115 | Present hand, phase, hearts-broken state, current-trick suit and cards, and round penalty information. |
| **M1 — Temporal/contextual** | 172 | M0 plus 52 completed-trick played-card indicators, a normalized trick number, and four one-hot current-trick play-position indicators. |
| **M2a — Player-specific history** | 380 | M1 plus 208 indicators identifying which of the four players previously played each card, relative to the acting player. |
| **M2b — Inferred void suits** | 184 | M1 plus 12 indicators for suits in which the other three players have publicly demonstrated they are void. |

**M2a and M2b independently extend M1.** They are not cumulative: M2a does not receive the M2b void-suit features, and M2b does not receive M2a's player-specific card history.

### Observation encoding

The 115 baseline observation entries include:

- Play/pass phase (1) and hearts-broken state (1).
- Current-trick suit / first-trick context indicators (5 total across their designated positions).
- Cards in the current player's hand (52).
- Cards already in the current trick (52).
- Normalized per-player penalty scores, relative to the acting player (4).

M1 appends `52 + 1 + 4 = 57` features. M2a then adds `4 × 52 = 208` features, while M2b instead adds `3 × 4 = 12` features. The action space is 52 card indices; legal-action masking constrains selection to valid moves.

## Architecture and training

**Environment:** A four-player, agent-environment-cycle (AEC) PettingZoo wrapper around an adapted Hearts engine. It handles passing, legal actions, trick resolution, penalty scoring, and shooting-the-moon logic. Relevant public game-state history is encoded in each acting player's observation.

**Learning:** A shared-policy actor–critic system built with TensorFlow/Keras. Experiences from all four player seats contribute to updates during self-play.

| Setting | Experimental configuration |
|:--|:--|
| Actor | Fully connected network, three 256-unit ReLU hidden layers, 52 output logits |
| Critic | Fully connected network, three 256-unit ReLU hidden layers, one value output |
| Optimizer | Nadam, learning rate `0.0001` |
| Discount factor | `0.99` |
| Critic-loss coefficient | `0.5` |
| Optimization batch | Five complete hands |
| Training budget | 10,000 complete hands per model (approximately 2,000 batch updates) |
| Training seed | Base seed `814`, with derived per-hand seeds |

The input width depends on the observation representation. Consequently, the four networks do **not** have identical parameter counts, despite sharing hidden-layer widths.

## Evaluation protocol

The trained agent was placed in each of the four seating positions against three opponents selecting uniformly among their legal actions. Each seat was evaluated on 1,000 hands using a deterministic deal schedule and separate deterministic action-selection random-number streams; that produces **4,000 evaluations per trained model**. The random-action baseline was evaluated under the corresponding protocol.

Two metrics were collected:

1. **Average penalty points per hand** — lower is better.
2. **Individual-hand win rate** — lowest-penalty hand wins, with fractional credit for tied lowest scores.

These measurements describe the outcomes of individual hands, **not complete multi-hand Hearts matches**.

## Results

| Policy | Observation features | Mean penalty / hand ↓ | Hand win rate ↑ |
|:--|--:|--:|--:|
| Random legal-action baseline | — | 6.551 | 25.5% |
| M0 | 115 | 4.224 | 41.4% |
| **M1** | **172** | **3.552** | **45.0%** |
| M2a | 380 | 3.656 | 45.0% |
| M2b | 184 | 3.910 | 44.1% |

**M1 reduced observed mean penalty by approximately 15.9% compared with M0** (`(4.224 − 3.552) / 4.224`) and increased hand win rate by 3.6 percentage points. Both M2a and M2b outperformed M0 on these overall metrics, but neither lowered average penalty below M1.

### Penalty points by candidate seat

| Policy | Seat 0 | Seat 1 | Seat 2 | Seat 3 |
|:--|--:|--:|--:|--:|
| Random | 6.264 | 6.458 | 7.039 | 6.441 |
| M0 | 4.273 | 4.134 | 4.480 | 4.009 |
| M1 | 3.454 | 3.676 | 3.465 | 3.613 |
| M2a | 3.772 | 3.717 | 3.678 | 3.458 |
| M2b | 3.838 | 3.909 | 4.078 | 3.814 |

### What these results mean

The performance gain from M0 to M1 is consistent with the idea that public card history and temporal context can make an observation representation more useful. It does **not** show that any one of M1's three added feature groups caused the improvement; those were introduced together.

The M2a and M2b comparisons also do not establish that opponent-specific history is intrinsically unhelpful. Larger input layers alter model capacity and optimization, while a fixed training budget and random evaluation opponents may affect the usefulness of additional features.

## Repository layout

```text
ML-Hearts/
├── README.md
├── requirements.txt
├── .gitignore
├── Final_Model.py             # Current root-level code; may be an older configuration
├── hearts_env.py              # Current root-level environment
├── HeartsEngine.py            # Adapted Hearts game engine
├── Card.py
├── Deck.py
├── Hand.py
├── Player.py
├── Trick.py
├── CardTest.py
├── DeckTest.py
├── experiments/
│   ├── generated/             # Common-code variants; not authenticated original runs
│   │   ├── M0/
│   │   ├── M1/
│   │   ├── M2a/
│   │   └── M2b/
│   └── historical/            # Optional: exported from your original local Git history
└── tools/
    ├── export_historical_experiments.py
    └── verify_generated_variants.py
```

Each generated variant folder includes its own `Final_Model.py`, `hearts_env.py`, and `model_config.py`. **The neural-network, training, and evaluation logic is identical across those generated folders.** The configuration selects which observation fields are emitted and uses separate new output filenames for model weights.

### Historical-source provenance

This project was developed iteratively, and the original local repository contains named Git checkpoints, including `m0-baseline`, `m1-temporal`, `m2`, and `phase1-stabilization`. The generic `m2` tag is **not assumed to correspond to M2a or M2b** without inspecting that commit's observation code.

The helper `tools/export_historical_experiments.py` scans those commits and other local revisions, reports detectable observation dimensions, and can export exact file contents from a selected commit. Use those original snapshots for claims about which code generated the reported research results.

## Setup

Requires a compatible version of Python and the packages listed in `requirements.txt`. The requirements list intentionally does **not** claim to lock the exact package versions used for the final research runs.

From the repository root in **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The generated variants import the supporting game modules from the repository root. Set `PYTHONPATH` before launching a variant:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\experiments\generated\M1\Final_Model.py --quiet
```

When prompted, select:

- `train` — train a new model for 10,000 hands (saves weights).
- `val` — evaluate an existing, compatible checkpoint versus random legal-action opponents.
- `play` — play against agents using the trained policy.

For other generated variants, replace `M1` in the path with `M0`, `M2a`, or `M2b`. Training creates new weight files with variant-specific `portfolio_*.weights.h5` names in the working directory. These filenames are **not** claimed to be the original experiment checkpoint names.

If using a previously saved checkpoint, match its original **architecture, observation dimension, feature ordering, and training revision** before attempting to load or evaluate it. A mismatched checkpoint cannot be validated by changing a filename alone.

### Static source checks

```powershell
python tools\verify_generated_variants.py
python -m compileall -q experiments\generated
```

These checks inspect the configuration and Python syntax. They do not execute full training or guarantee that a reconstructed run reproduces the original measurements.

### Recover the original experimental source

Because the original snapshots are available in your **local Git history**, use:

```powershell
python tools\export_historical_experiments.py --scan
```

Read the printed commit IDs and detected input dimensions. Then export a selected commit, for example:

```powershell
python tools\export_historical_experiments.py --model M0 --ref m0-baseline
python tools\export_historical_experiments.py --model M1 --ref m1-temporal
```

Do **not** label `m2` as M2a or M2b until the scan confirms its observation dimension. For other experiments, pass the SHA displayed by the scan. The export command verifies that the model dimension matches the requested variant and writes an exact-source manifest into `experiments/historical/<model>/`.

## Reproducibility and limitations

- The published results represent a limited number of trained checkpoints; independent retraining across multiple seeds was not completed for this comparison.
- Evaluation against uniformly random legal-action opponents does not establish strength against experienced humans, heuristic strategies, or adaptive RL opponents.
- M1 introduces history, trick number, and play position together, so individual contributions remain unresolved.
- Input sizes differ, so parameter counts and optimization dynamics are potential confounders.
- The CSV-level and table-level summaries in the paper are not a substitute for raw hand-level evaluation logs or original checkpoint files.
- The generated folders are derived from a later uploaded M2b implementation. They are useful as code examples or new-run configurations, but **they must not be presented as the exact code that produced the earlier M0/M1/M2a/M2b measurements** without verification against original Git commits.

Potential follow-ups include per-feature ablation, parameter-matched architectures, independent training seeds and uncertainty intervals, and evaluation against strategically competent opponents.

## Attribution and academic context

The underlying Hearts game code was adapted from [Daniel Corin's Hearts implementation](https://github.com/danielcorin/Hearts), and the multi-agent environment follows the PettingZoo/Gymnasium interface approach. Preserve any applicable upstream copyright notices and license conditions when redistributing adapted components. The repository's own `LICENSE.md` should also be reviewed before reusing the code.

This research was completed as a CSCI 693 capstone project. The accompanying IEEE manuscript, *How Observation Representations Affect Reinforcement Learning in Hearts*, contains the detailed methodology, related research, full result tables, and discussion of limitations.

## Author

Montana Pawek · Reinforcement learning, multi-agent systems, sequential decision-making, and empirical software experimentation.
