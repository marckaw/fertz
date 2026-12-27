# fertz

[![CI](https://github.com/marckaw/fertz/actions/workflows/ci.yml/badge.svg)](https://github.com/marckaw/fertz/actions/workflows/ci.yml)

fertz solves hydroponic and fertigation recipes. You give it a set of fertilizer products, a water analysis, and nutrient targets, and it finds the doses that hit the targets with the fewest products, plus the acid needed to reach your target pH. It's for growers who mix their own nutrients from single-ingredient salts and commercial blends.

This project was written with Claude Code as the coding assistant. Design, review, and testing are by the author.

## Features

- A model that turns product doses into delivered ppm (low, average, and high for the water) and a score against your targets.
- A five-phase solver (pymoo differential evolution) that drops products it doesn't need.
- A pH and acid model: activity-based speciation, Ca and Mg ion pairs, and CO2 exchange, checked against PHREEQC.
- Recipes as layered overrides, so a recipe is only what differs from the defaults.
- A command line and a PySide6 desktop window over the same API, plus a Windows build.
- Export of a solved batch to a plantz server (a separate project, not included), which draws the mixing sheet.
- A concentrate report in that export: acid doses, pH, a chelate check, and dilution top-ups.

## Install

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

1. Clone the repo: `git clone https://github.com/marckaw/fertz.git`
2. Open the folder: `cd fertz`
3. Install with the GUI: `uv sync --extra gui`

Leave out `--extra gui` for the command line alone. Without uv, `pip install -e ".[gui]"` in a virtual environment does the same.

On Windows you can skip Python. Download `fertz-windows.zip` from the Releases page, unzip it, and run `fertz.exe` inside the folder.

## Run

Score a saved recipe without searching:

    uv run fertz --recipe LEAFY 100 --evaluate-only

Solve one from scratch (this takes tens of minutes):

    uv run fertz --recipe SUCCZ 60 ACID --seed 7

Open the GUI:

    uv run fertz-gui

The first run creates your data folder and says where it is. `--recipe` takes override layers in order, so `--recipe SUCCZ 100 ACID XTRAZ` is a recipe nobody saved. Other options: `--water RO` or `--water Tap`, `--water-mix Tap=3,RO=1`, `--gallons`, `--ph`, and `--seed`. `uv run fertz --help` lists them all.

## Configuration

fertz keeps its data (products, parameters, recipe layers, solved snapshots) in one folder and saves your edits there. It picks the folder in this order, and the first match wins:

1. `--data-dir DIR` on the command line (`--data` also works).
2. The `FERTZ_DATA_DIR` environment variable.
3. A `data/` folder in the repo (a clone that has one), or beside `fertz.exe` (an install that already has one).
4. A per-user folder. fertz fills it from the bundled sample data the first time it's missing or empty, and never overwrites a file in it. Later releases don't re-seed it.

A folder you name in 1 or 2 works the same way: if it's missing or empty, fertz fills it with the sample data, so `--data-dir` can start a second set of recipes. A folder that already holds other files is left alone, and fertz stops with an error if it has no fertz data.

The per-user folder is:

| System | Folder |
|---|---|
| Linux | `~/.local/share/fertz` |
| macOS | `~/Library/Application Support/fertz` |
| Windows | `%LOCALAPPDATA%\fertz` |

The CLI prints the folder in use on stderr, and the GUI shows it in the status bar. If the GUI can't start (a bad data folder, for example), it shows the error in a message box.

fertz doesn't draw a mixing sheet itself. The GUI's **Export mixing sheet** button sends the batch data to a plantz server (a separate project, not included here), and that server draws the sheet. The data is a row per active ingredient, the parameter and result snapshot, and the concentrate report.

Without a server, the button stays disabled and fertz writes no file. You read the doses in the GUI's Doses tab, which lists them in mixing order, or in the command line's output. Neither shows the concentrate report. To write your own receiver, start from the request described in [fertz_gui/plantz_post.py](fertz_gui/plantz_post.py).

To turn export on, set both variables (on Windows, as user variables), then restart fertz:

| Variable | Meaning |
|---|---|
| `FERTZ_PLANTZ_URL` | Base URL of the server. Unset or empty disables posting. |
| `FERTZ_PLANTZ_KEY` | The bearer key the server expects. |

Under WSL, fertz reads both from the Windows user environment when its own environment lacks them.

## Concentrate report

The export carries a report for mixing the recipe as a concentrate and diluting it later. For each concentrate factor (`factors` in `concentrate.json` in your data folder, where the first is 1x, the recipe itself), fertz multiplies the products and leaves the water volume alone. It then reports:

- Acid doses sized for that concentrate, with their low and high bounds and staged additions. A 2x concentrate needs less than twice the 1x acid, because the water's alkalinity doesn't double.
- The predicted pH at each stage: freshly mixed, rested, and open to air.
- A chelate check. It flags any EDTA-held metal whose chelated share drops more than `EDTA_DROP_WARN` below its 1x share.
- Dilution top-ups: the acid to add per quart of diluted feed, for each dilution strength listed for the recipe under `targets` in the same file.

A recipe that doses supplementary water gets no report. A data folder without `concentrate.json` uses built-in defaults.

## Sample data

The sample data covers about 50 products (single salts, acids, chelates, and a few commercial blends) and three water records: Tap H2O, RO H2O, and RO H2O (Inferred). Tap H2O comes from one municipal water quality report. Replace its values with your own report before you trust a recipe on your water, because boron, bicarbonate, and hardness vary a lot from town to town. RO H2O is reverse osmosis permeate, with the small residual bicarbonate, calcium, and sodium it carries. RO H2O (Inferred) is the same permeate with its bicarbonate, and the ions that balance it, raised to the alkalinity that one real acid dose implied.

Six saved recipes ship with solved layers: `SUCCZ-60`, `SUCCZ-60-ACID`, `SUCCZ-60-ACID-XTRAZ`, `LEAFY-100`, `LEAFY-100-ACID`, and `LEAFY-100-HYDRO`. The name is the chain of layers (`SUCCZ`, then `60`, then `ACID`), and each one rebuilds exactly from its chain.

## Specifications

The model scores each nutrient and ratio as a squared natural log of delivered over target, so being 2x over costs the same as being half. Ratios are scored under all nine low, average and high combinations of the two waters, and the worst case counts. Products carry their label composition, a purity derate and, for the pH model, their titratable species.

The solver runs INITIAL, LIMITS, PRE-MIN, MINIMIZE, and BOUNCE. LIMITS escalates a weight until nothing sits below its dispensing minimum. MINIMIZE escalates a second weight until dropping another product costs more quality than the simplicity is worth. Each phase ends on its own patience, with no time budget, so a full solve takes 25 to 45 minutes. A fixed `--seed` makes a run repeatable.

The pH model returns the acid dose that brings the final mix to your target pH. It uses charge-specific activity coefficients (Davies), polyprotic proton series for phosphate, ammonium, and bicarbonate, Ca and Mg ion pairs with phosphate, sulfate, and bicarbonate, and a CO2 boundary: the dose assumes a rested, open batch 90% of the way to open-air equilibrium.

What it was checked against: PHREEQC 3.7.3 with `phreeqc.dat`, on three saved recipes. Inside the validated range the model's acid dose is within 2% of PHREEQC's.

| Condition | Validated range |
|---|---|
| Target pH | 5.0 to 7.0 (`ENVELOPE_PH_MIN` to `ENVELOPE_PH_MAX`) |
| Temperature | 50 to 86 F (`ENVELOPE_TEMP_F_MIN` to `ENVELOPE_TEMP_F_MAX`; the dose is for 77 F, with no temperature input) |
| Ionic strength | Up to 0.5 mol/L (checked at 0.007 to 0.013) |

What isn't validated:

- Nothing here is checked against a measured titration. The 2% above compares the model with PHREEQC, not with a real tank.
- Concentrates. The concentrate report runs the same model at its higher factors, but those results aren't compared with PHREEQC, and nothing checks that the salts stay dissolved. Stronger stock solutions aren't covered at all.
- Mixes above 0.5 mol/L ionic strength (the model warns).
- Gas-transfer kinetics, metal complexation, precipitation, and storage drift (algae, urea hydrolysis, microbial nitrate use).
- Target pH outside 5.0 to 7.0 (`ENVELOPE_PH_MIN` to `ENVELOPE_PH_MAX`). The ion pairs the model carries are chosen for a target near pH 6.

[docs/ph-model-envelope.md](docs/ph-model-envelope.md) has the numbers and the rule behind each limit. [docs/design.md](docs/design.md) covers the model, the solver and the GUI in detail.

## Development

```
uv run pytest -q -m fast
```

That runs the fast tests (under a minute, no PySide6 needed). Drop `-m fast` to include the slow and GUI tests. Lint with `uv run ruff check .`. To build the Windows folder yourself, run on Windows Python: `uv sync --locked --all-extras --group build`, then `uv run pyinstaller fertz.spec --noconfirm`. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

See [LICENSE](LICENSE).
