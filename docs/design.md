# FERTZ design notes

How the model and the solver work, and why some parts look the way they do. The README covers install and use. The pH model's validated range is in [ph-model-envelope.md](ph-model-envelope.md).

FERTZ started as a port of a spreadsheet optimizer: a model (about 1,780 formulas turning product proportions into delivered ppm and a score) and a search (a commercial solver add-in, supervised by about 2,400 lines of macros that adjusted weights between phases). The model was ported as written and the search engine was replaced. The spreadsheet is no longer part of the project; code comments call it "the original optimizer", or "the original". `fertz/model.py` and the `data/` tree are the whole implementation.

## Recipes are chains, not snapshots

A recipe is only its differences, and the layers compose:

```python
from fertz import Formulation, solve

f = Formulation.load("data", overrides=("SUCCZ", "60", "ACID"))
result, log = solve(f, seed=7)
print(log)
```

`defaults.json` holds every settable parameter. Every `Formulation` starts from it, with no explicit layer needed. Layers apply left to right on top of it, and a later layer wins where two set the same parameter. That's what makes a narrow layer composable with anything.

| Layer | What it is |
|---|---|
| `LEAFY` | The leafy-crop family: its own K2O:N band and Fe floor on top of the baseline. |
| `SUCCZ` | The succulent family: its own K2O:N and NH4:urea bands, chloride limit, Fe floor and batch gallons. |
| `60` / `100` | The absolute nitrogen target, and nothing else. |
| `ACID` | Turns on HCl and H3PO4 beside H2SO4 (static, minimized) for the acid allocation. |
| `XTRAZ` | The extra-strength variant: enables the extra product set. |
| `HYDRO` | A partial hydroponic modifier: working pH and the trace-metal maxima (not a full profile). |
| `*-SOLVED` | One per saved recipe: the solved proportions that recipe arrived at. |

Layer contents change as the data is tuned. Open the files in `data/overrides/` for the current numbers. The six saved recipes (`SUCCZ-60`, `SUCCZ-60-ACID`, `SUCCZ-60-ACID-XTRAZ`, `LEAFY-100`, `LEAFY-100-ACID`, `LEAFY-100-HYDRO`) rebuild exactly from their chains, and combinations nobody saved work too:

    python solve_cli.py --recipe SUCCZ 100 ACID XTRAZ

The `P_*` values are outputs of a search, not inputs to one. Keeping them in their own layer means the token layers describe the problem (targets, ratios, limits) rather than one answer to it. Chain the tokens to define a formulation. Add the `-SOLVED` layer only to start from where that run finished.

## Base water

The model reads its base waters from the water product files under `data/products/` (`tap-h2o.json`, `ro-h2o.json`). The shipped Tap H2O record is one municipal water quality report. Replace its values with your own report before trusting a recipe on your water. RO H2O is point-of-use reverse osmosis permeate. It isn't chemically pure: the shipped record carries about 50 ppm bicarbonate, 2.95 ppm calcium and 2.86 ppm sodium, and feeding the real analysis in moves the score substantially.

Nutrients are stored as low, average and high. Where only an average is known, the low and high are mapped onto it, so that nutrient contributes identically at all three aggregations and can't skew a worst-case comparison toward a spread nobody measured.

The report's fluoride, barium and nitrite figures are left out of the product records. Barium is worth knowing about: at 0.3 ppm against roughly 30 ppm sulfate it's already several times supersaturated, so a faint white BaSO4 precipitate in a sulfate-heavy stock tank is expected and benign.

Boron is the parameter to watch. RO barely touches it (0.05 ppm source against 0.038 ppm permeate) because at drinking-water pH boron is neutral boric acid, which defeats both the charge and size rejection mechanisms. Some field studies find permeate higher than feed. Boron also has one of the narrowest deficiency-to-toxicity windows of any micronutrient, so it's the one input where testing your source water matters more than treating it.

## All ratios are scored across water aggregations

Every ratio is evaluated under the full cross product of {low, average, high} for numerator and denominator: nine combinations, and the worst one is scored. A mix can't pass Fe:Mn on average water and fail it on hard water with nothing in the score to show it. The ideal term still applies only to the average-over-average case, because an ideal is a preference about the typical mix, not a constraint the extremes must satisfy.

A single-nutrient band (bicarbonate) uses the same machinery. Only the numerator aggregation applies, so the nine variants collapse to the three distinct values such a band wants.

## What the tests check

The model is checked against its own explicit contracts. The tests live in `tests/test_scripts.py`, which runs the root `test_*.py` scripts it lists, marked `fast`, `slow` or `gui`. It names each script it leaves out and why, and a test fails on a script that is neither listed nor named. Some listed scripts need files that only the development repository has, and are skipped elsewhere.

- `test_paths.py` covers override chains, water analyses, aggregation ordering, ratio structure, model invariants and deterministic LIMITS and MINIMIZE paths.
- `test_solver_state.py` runs serial bounded DE regressions for population fitness refresh, buffer-total acceptance and fallback, and finalization, save and reload.
- `test_evaluate_batch.py` compares scalar and batched evaluation field by field.
- `test_chemistry.py` checks the pH and acid model's focused invariants.
- `test_concentrate.py` checks the concentrate report: the acid at each factor, the dilution top-ups and the chelate check.
- `test_gui_reconstructions.py` and `test_mixing_sheet.py` cover values and behavior derived by the GUI layer.

## The 0.001 substitution

In `errors.py`, when a ceiling is zero the kernels substitute `NOMINAL_FLOOR = 0.001` and penalize anything above it. A nutrient whose maximum is left blank doesn't become unconstrained, it acquires a very tight ceiling. That's dormant today, because every nutrient carrying a non-zero weight also has a real ceiling. It's a latent trap for the next nutrient added without one.

## Behaviours worth knowing

These are places where otherwise-similar rows differ, each for a reason. All are captured in code with comments.

### Purity and chemistry.fraction

`purity` is the assay derate. The dose is divided by it (a 74% product needs 1/0.74 of the material for the same nutrient delivery), and the pH and ionic-strength block is handed the active mass, dose times purity, so a derated product's moles come out right. `chemistry.fraction` is the titratable-species share of that active mass (a hydrate's anhydrous share, Agsil's SiO2-equivalent 0.528). It applies only when the block converts mass to moles. Record an assay in one field or the other, never both. A product whose `composition` is already the as-sold grade keeps `purity` 1, because moving a species fraction into `purity` there would derate the dose twice. `test_chemistry.py` checks that a single-compound fraction reproduces its composition's moles.

Purity divides the quantity but not the ppm. A less pure product needs more material to deliver the same nutrient. Purity enters the anchor only for rows where the stated composition is that of the pure compound and the product is a solution of known strength.

### The normalized minimum takes four forms

- `clamp_scaled` (most nutrients): the scaled floor, capped by the toxicity ceiling. You can never be required to supply more than is safe. When the cap bites, the conflict detector reports it.
- `drain` (chloride, sodium): the raw floor times the leaching fraction. Both are mobile ions that leach with every irrigation rather than being held by the medium, so their requirement tracks drainage, not feed strength. Both are tolerated rather than wanted, which is why they get no ceiling clamp.
- `raw` (bicarbonate): unscaled. It's a pH buffer, not a nutrient, and the amount needed depends on the water's alkalinity and nothing else.
- `scaled` (silicon): no clamp, because its ceiling is defined as equal to its floor and a clamp would be a no-op.

### Switching weights test different aggregations

The `X_Min_W` rules check `X_Total` for micronutrients but `X_Min_L`, the low-water total, for macronutrients. Micronutrients come entirely from what's dosed, so the average is the whole story. Macronutrients come partly from the water, so the soft end of the supply is the case that can fall short. Chloride and sodium also carry a small weight even when satisfied (0.001 and 0.0001), which keeps mild downward pressure on two nutrients with no upper benefit.

### Two products choose their anchor conditionally

(NH4)2S2O3 anchors on nitrogen or sulfur, and NaCl on chloride or sodium, depending on which target binds. Both are meaningful sources of either nutrient, so which one drives the dose depends on what the formulation is short of.

### "ph Down" is a blended acid stock

It's a commercial product, 20% phosphoric acid (H3PO4) with 7.5% monoammonium phosphate (NH4H2PO4), so it can't carry one coupled `acid_speciation` chain the way HCl, H2SO4 and H3PO4 do. `acid_stock` instead supports an optional `secondary` species. H3PO4 is the primary, with its own `acid_speciation`, molarity and reference basis for moles-to-dose. The monoammonium phosphate rides along at a fixed molar ratio to it (`chemistry.secondary_acid_components`, where each entry's `count` is that ratio, not a stoichiometric atom count). Its two independent proton centers (NH4+, H2PO4-) add their own release on top of H3PO4's coupled one. ph Down is a real member of the same proton-demand-normalized acid group the other three compete in (the acids-sum-to-1 rule in `_proportions`), so turning it on takes share away from them. Its `acid_stock.density` is an engineering estimate, not a sourced lab figure like the other three's.

### Supplementary water is opt-in

`Acid_Include_Supplementary_Water` defaults to false. In that mode, Extra RO H2O and Rain still contribute their volume, nutrient ppm and dilution, but their alkalinity is omitted from titrated-acid loading. Enabling it includes their bicarbonate inventory in that loading. Base-water bicarbonate is conserved in either mode, and speciation uses the final mix volume.

`Buffer_Include_Supplementary_Water` is separate, and also defaults to false. In that mode, Extra RO H2O and Rain's bicarbonate is left out of the HCO3 min, ideal and max band, ratio-block scoring, the toxicity check, and the basis the NaHCO3 and KHCO3 buffer products are implicitly dosed against. Every other nutrient, and both waters' own dilution contribution, are unaffected by either setting.

### Smaller ones

Mg Prills carries two species, a nitrate and oxide blend with different molar masses, so the second species governs the third and fourth ion groups in the ionic strength sum. Acid contributions are scaled by dilution: the dose is computed against the base batch but spreads through the full volume, including supplementary water. The objective carries a constant offset of 100, which keeps it strictly positive and cancels out of every comparison.

## Scoring and chemistry

Everything is squared natural logs. Error is scale-free, so being 2x over target costs the same as being half of it. That's why one weight scale works across boron and nitrogen alike.

Zero returns 1e6, not infinity. A large finite penalty acts as a soft barrier the search can climb out of.

The ratio chain resolves by fixed-point iteration. Rates reference totals that doses produce, and iterating to convergence gives the answer without hardcoding an evaluation order, so extending the chain needs no evaluation-code changes.

Rates, derived floors and switching weights are structured data (see `expressions.py`), so there's no `eval` and no formula text at runtime. `test_paths.py` asserts it.

### pH and activity

pH is hydrogen-ion activity, the convention used by [USGS PHREEQC](https://water.usgs.gov/water-resources/software/PHREEQC/documentation/phreeqc3-html/phreeqc3-48.htm). Weak ammonium, phosphate and bicarbonate species are evaluated as signed, mole-based two-state balances. Coupled polyprotic species use a `proton_series`: successive state weights share their mass-action ratios, so the dissociations aren't approximated as independent logistic terms. Agsil 16H uses this shape on its label's K2O, SiO2 and H2O basis: the K2O-derived charge sets its oxide-reference bound-proton count while the SiO2 centers speciate.

Charge-specific activity coefficients sit inside each mass-action ratio, and neutral species have unit activity coefficient. At 25 C the model is Davies, `log10(gamma_z) = -0.51 z² (sqrt(I)/(1 + sqrt(I)) - 0.3 I)`. It uses the analytical ionic strength of the final mix: waters, formula salts, each blend's label ions and the acids' own ions from one extra sizing pass, all in their as-added state. A blend's ions include its micronutrients and the unlisted counter-ion that closes its charge balance, at 1.5 z² per equivalent, with a low and high range in the pH and acid band.

Ca and Mg ion pairs with phosphate, sulfate and bicarbonate (CaH2PO4+, MgH2PO4+, CaHPO4, MgHPO4, CaSO4, MgSO4, CaHCO3+, MgHCO3+; constants from `phreeqc.dat`) shift the phosphate and carbonate proton counts and the phosphoric acid dose. `ion_pair_state` solves free Ca and Mg in four fixed passes, identically in the scalar and batch paths, from the final mix's Ca, Mg, S (as sulfate) and P totals and its conserved dissolved inorganic carbon. The pairs aren't fed back into the ionic strength. The set is chosen for a target near pH 6, so CaCO3, MgCO3, CaPO4-, MgPO4- and the K and Na pairs are absent. The model reports, but doesn't reject, `I > 0.5 mol/L`. Complexing or multivalent mixes can need Pitzer or SIT treatment earlier. The concentrate report applies this same model at its higher concentrate factors, without a comparison against PHREEQC. Strong-acid and fixed strong-base equivalents (such as KOH's `direct` form) remain stoichiometric and aren't divided by a monovalent coefficient. Several of these structured components are cross-checked against real PHREEQC output in `test_chemistry.py`.

Bicarbonate uses one shared 25 C thermodynamic pKa1 (6.35). Product and water records name that model constant symbolically, and their evaluated chemistry resolves it to a numeric Ka before the same charge-specific mass-action calculation. This doesn't establish a general carbonate-system model outside the documented temperature, activity and carbon-boundary assumptions.

A quantified carbonate species in `blend_titration` declares `"type": "carbonate"`. It carries the canonical two-step carbonate `proton_series` (pKa 6.35 and 10.33, charges `[0, -1, -2]`) and a documented reference bound-proton count. Unlike an ordinary inferred blend species, it's also conserved dissolved inorganic carbon: it contributes its initial alkalinity, residual HCO3 and the selected CO2-exchange sensitivity. Its counterions stay out of the ionic strength unless the product data identifies them.

Pure titrated acid dose uses mean activity-based proton release. HCl, H2SO4 and H3PO4 carry explicit ordered `acid_speciation` chains, and completely dissociated protons are represented separately from weak steps. Their dose is the proton demand divided by the target-pH mean release, using the same charge-specific activity ratios as other equilibria rather than acid stock concentration.

## The solver

Five phases, each with a weight ladder:

    INITIAL   soft limits, wide search: find the shape of a good answer
    LIMITS    soft limits throughout, escalating Limits_W_max in repeated
              steps until nothing sits below its dispensing minimum, then
              hard limits switch on for every phase after this one
    PRE-MIN   introduce the minimize pressure gently, one rung
    MINIMIZE  escalate Minimize_W in repeated steps until dropping another
              product costs more quality than the simplicity is worth
    BOUNCE    final polish with the product set pinned

LIMITS and MINIMIZE don't stop the first time the search settles down. They check the real stopping condition (`Limits_count == 0`, or a product-set change that fails `Quality_PassFail` and `Model_PassFail`) and, if it isn't met yet, step the weight ladder and keep searching in the same continuous DE run. Each escalation rescales `ErrorValueFactor` so the objective stays continuous. Without that, a weight change reads as a sudden regression and convergence fires immediately. LIMITS and MINIMIZE also get a shorter patience than the other phases (`PHASE_PATIENCE`).

There's no time budget. `solve()` and `Driver.run()` take no `budget` argument: a phase, and each ladder step within it, runs until patience, the initial hold, or the step timeout (below) says it's done. The initial hold is a flat 600 s for every phase.

MINIMIZE also has a second, faster mechanism on top of its ladder (`Driver._minimize_react`). On every generation, the instant a trial's active product set differs from the last one reacted to, the ladder restarts from its gentle rung, without waiting for patience to expire. It notices fast and decides slow: whether the new set is worth keeping is still the patience-gated job of `_minimize_step`. Landing back on the last accepted set stops the phase outright (`ERROR:  LOOP` in the log), and the log carries `OLD:` and `NEW:` binary product-set dumps to go with it.

### Search engine: pymoo's DE (ask/tell)

The search itself (`Driver._search`) runs on [pymoo](https://pymoo.org)'s `DE` algorithm through an explicit ask/tell loop, one generation per iteration. It doesn't use scipy's `differential_evolution` convenience function. scipy's default strategy (`best1bin`) builds every trial from the single best population member, which collapses population diversity once a phase settles near a local optimum: the difference vectors driving mutation shrink toward zero and the search stalls even as LIMITS and MINIMIZE keep escalating their weight. Owning the loop also makes three changes possible:

- `target-to-best/1/bin` in place of `best1bin`. Every trial still blends toward the best member, but starts from its own target individual rather than the best itself, which keeps per-individual variation alive.
- F/CR dithering, reassigned every generation. F keeps scipy's default dithering range (0.5 to 1.0). CR is centered on `min(0.2, MUTATION_ITEMS / free products)` with `MUTATION_ITEMS = 5` (halved in BOUNCE): how many ingredients should change per trial, tuned by hand to 5-7. scipy's default recombination of 0.7 would change about 20 of about 29 ingredients per trial for a typical recipe.
- `_ZeroInjection`, a repair operator run every generation that snaps a few coordinates of freshly-bred offspring to exactly zero. A product's dose only reaches zero at `proportion == 0` exactly (or, in hard-limits phases, below its dispensing floor), and DE's mutation and crossover have no mechanism that snaps a continuous coordinate to a bound. This operator makes "drop this ingredient" reachable on purpose. pymoo's `ImprovementReplacement` keeps an injected offspring only if it scores better, so it's safe to run unconditionally.

`popsize` is a multiplier on the variable count, 10 per variable in every phase. Constants still marked as untuned starting guesses: `DITHER_CR_SPREAD`, `ZERO_INJECT`, `ZERO_INJECT_MAX` and `ZERO_INJECT_RANK_DECAY`.

### Performance

`evaluate_batch()` scores the whole population in one call instead of one individual at a time, behind `USE_BATCH_OBJECTIVE = True` (`fertz/solver.py`). It measured about 11.6x faster per generation. `fertz/errors_batch.py` and the `_batch` methods on `Formulation` are the numpy-vectorized siblings of the scalar path, and `test_evaluate_batch.py` checks the two agree.

### Convergence

Convergence isn't simply "the score stopped moving". Five mechanisms interact:

1. An initial hold suppresses detection right after a weight change. It's armed once, at the true start of a phase, and a mid-phase ladder step doesn't re-arm it.
2. A significance test keeps the search from chasing floating-point noise.
3. Patience drops when the active product set changes and quality is still under 95% of ideal.
4. A step timeout, independent of patience, abandons a phase whose model value hasn't moved at all since the phase began after 60 seconds, and allows one still making progress 540.
5. For LIMITS and MINIMIZE only, a changed-at-all gate (`ConvergenceMonitor.full_changed`) keeps patience alone from ending a step whose model value hasn't moved even one float ULP since the last reset. Patience measures "no significant change". The gate catches the narrower "no change whatsoever" case, which means there's nothing to decide yet, not that the step has settled.

Logs use fixed-width fields: an 8-character label, then numeric columns, so they line up in a monospaced font (`START:`, `INIT:`, `LIMITS:`, `PREMIN:`, `MIN:`, `OLD:`, `NEW:`, `ERROR:  LOOP`, `END:`, `DELTA:`, `TIME:`). `LIMITS` uses `W_0`, `W_max` and `Limits_count` and drops the percent columns. `MIN` carries a trailing `*` on a step that actually dropped a product. `MINIMIZE` and `INITIAL` are abbreviated to `MIN` and `INIT` because the full names overflow the field. A phase that ends before its ladder ever settles falls back to one summary line, so every phase logs at least something.

The exact search trajectory isn't reproducible from run to run unless you fix `--seed`, and a different seed or engine finds good regions by a different path and not necessarily the same optimum.

## GUI

    python gui.py

The GUI is a PySide6 window over the same `Formulation` and `solve` API that `solve_cli.py` uses. Nothing in `fertz/` changes for it. The left panel picks override layers (baseline defaults always load first, as in the CLI), batch volume and pH, and an optional fixed seed. The right panel shows doses, nutrient ppm at low, average and high, and a live solve log. The solve runs on a background thread, and the log is polled from the running `Driver`'s `SolveLog` rather than captured from stdout.

On WSLg, the GUI uses Qt's XWayland (`xcb`) backend and shrinks dropdown popup surfaces immediately before closing them, which avoids a WSLg compositor bug that can leave a closed dropdown painted over the window. Native Windows and ordinary Linux use Qt's normal backend unchanged. To force a backend while diagnosing a platform issue, set `QT_QPA_PLATFORM` before launch (for example, `QT_QPA_PLATFORM=wayland python gui.py`). WSLg maximizes any window to about 600 px, so there fertz turns a maximize into a window filling the Windows work area, and a second maximize restores the earlier size.

Stop cancels an in-progress solve. It's enabled only for a real solve, not Evaluate only (one fast score of the starting point). It sets a flag `Driver` checks first thing in its ask/tell loop (`Driver.request_stop`). The aborted phase's own commit bookkeeping is skipped, and the run returns whatever partial `Result` the last completed phase left behind. With no time budget, a run you don't stop continues until every phase's own patience and timeout say it's done.

Pause cooperatively stops at the next DE generation or local-optimizer callback, and becomes Resume. Paused time is excluded from every solver-facing elapsed clock: initial hold, patience, step timeout, slopes, progress, per-recipe batch duration and the final `TIME` log entry (the `START` and `END` stamps remain real time). Stop always wakes a paused solve. NEXT PHASE finishes the current phase from its best known point, with normal phase-end acceptance, restore and drop bookkeeping, then skips its remaining search and polish to enter the next checked phase. Pressed while paused, it advances but stays paused. NEXT STEP means only the LIMITS and MINIMIZE ladder-rung skip.

The Ingredients toolbar has one recipe-level acid control, Include supplementary water in acid calculation. It starts unchecked, immediately reevaluates through the normal undo and redo edit stack, and is saved with Save as layer. The adjacent Save ingredient changes button remains for product-spec edits only. The checkbox changes acid and pH dosing, not the supplementary water's nutrient or dilution contribution.

Run one solve at a time on a given machine. A second GUI window or `solve_cli.py` run against a solve already running doesn't just go slower, it silently changes both runs' timing.

### EXPORT sends the batch data

fertz draws no mixing sheet. EXPORT posts the ingredient rows in mixing order, the full parameter and result snapshot and the concentrate report (`fertz/concentrate.py`) to a receiving web app, which draws the sheet (`fertz_gui/plantz_post.py`, a worker thread, `TIMEOUT_S`). It writes no file, and a failed post shows a message box naming the error. The button stays disabled until you set `FERTZ_PLANTZ_URL`, so without a receiving server there is no mixing sheet and the GUI shows no concentrate report. See the README's configuration section for both variables. The recipe name the receiver groups by is the recipe picked in the left panel, or the custom chain joined by `-`.
