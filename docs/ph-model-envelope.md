# pH model validity envelope

What the acid-dose calculation was checked against, and where it was not. Issue #78 (T46, 2026-11-20). pH is a
target input: the model returns the acid that reaches it, and the pH tab's staged pH values come from the central
model's own buffer curve. Every PHREEQC figure
below is PHREEQC 3.7.3 with `phreeqc.dat`, rebuilt from the model's own ion inventory; no figure here is a
measured titration. Measured error is pending titration Tests 1 and 2 (#149, #151).

Sweep data: `reports/ph-envelope-sweep-2026-11.json` (not shipped), made by
`phreeqc-pipeline/sweep_envelope.py` on the saved LEAFY-100, SUCCZ-60 and SUCCZ-60-ACID recipes. Constants:
`chemistry.ENVELOPE_PH_MIN/MAX`, `ENVELOPE_TEMP_F_MIN/MAX`.

## 1. Condition

The production dose is for a rested, open batch: `CO2_Exchange_Fraction` 0.90 of the way from the fresh mix
(dissolved carbon conserved) to open-air equilibrium. This is a scenario value, not an elapsed time. The pH tab also
shows the fresh and the air-equilibrium doses; the 0.8-1.0 band is a judgment. Titration Test 2 (#149) replaces both.

## 2. Temperature

77 F basis. There is no temperature input. PHREEQC's acid for pH 6.0 at the recipes' 90 % exchange, against its 77 F
value: +1.1 to +1.4 % at 50 F, +0.7 to +0.9 % at 59 F, +0.3 to +0.4 % at 68 F, -0.3 to -0.4 % at 86 F. Every
change is within 2 %, so the supported range is 50-86 F with the 77 F dose. The model's temperature error is
the PHREEQC change above, not a model-versus-PHREEQC gap.

## 3. CO2 boundary

Open-air equilibrium uses Henry's constant 10^-1.468 mol/(L atm) at 25 C and 425.6 ppm CO2 in air. At 100 %
exchange, room CO2 of 425.6, 800 or 1500 ppm moves the RO HCO3 that the SUCCZ-60 observation implies only from 34.59
to 34.98 to 35.70 ppm (#215 rerun, 2026-11-22) (#149).

## 4. Ionic strength

Davies activity model, evaluated at the fixed point of the final state at the target pH (#207: families re-split,
Ca/Mg pairs, exchanged carbon). Above I = 0.5 mol/L the result still evaluates and carries a warning. Checked only on
the three saved recipes, where model I is 0.0069-0.0127 mol/L against PHREEQC's 0.0068-0.0125.
Concentrated mixes are outside the checked range.

## 5. Target pH

Claimed range: **pH 5.0-7.0**; both ends are the sweep's limits, not failures. The rule: the widest run of 0.25-step
targets around 6.0 where all three recipes, fresh (0 % exchange) and at 90 %, have model acid within +/-2 % of
PHREEQC's. Inside it model acid against PHREEQC's is -0.14 to -1.47 % fresh, where a dose is needed, and -0.26 to
+0.23 % at 90 % exchange, the production dose. The `pH` parameter outside the range gives a non-fatal warning
(`Result.target_pH_warning`).

Fresh stage near its own pH: a fresh mix sits at pH 6.70-6.74 before any acid (PHREEQC, closed system), so its dose
falls to zero there. At pH 6.75 and 7.0 both the model and PHREEQC dose no fresh acid. Between the grid points the
fresh-stage relative gap passes 2 %: -1.6 to -1.9 % at 6.55, -1.9 to -2.7 % at 6.6, -2.5 to -4.9 % at 6.65, and at
6.7 -4.9 % (LEAFY-100), -6.3 % (SUCCZ-60) and -100 % (SUCCZ-60-ACID, model 0 against PHREEQC's 0.017 meq per batch).
The absolute miss stays at or under 0.003 meq/L, far below any titration's resolution, so the range keeps 7.0
(the user, 2026-11-20). Report section `fresh_stage_fine`.

No pH-8 pairs. The pairs the model carries (eight Ca/Mg pairs with H2PO4-, HPO4 2-, SO4 2- and HCO3-) are chosen for
a target near pH 6. CaCO3, MgCO3, CaPO4- and MgPO4- are absent. Carbon-dioxide loss alone ends at pH 6.27
(LEAFY-100) and 6.39 (SUCCZ-60) at the production dose, so a tank reading above pH 7 after storage is biological
or chemical drift (section 7), which pairs cannot predict.

## 6. Included products

Water records, formula salts, acids, and blends that have a provisional titration record
(`chemistry.blend_titration` in `data/products/*.json`, valid for target pH 4.5-8.0). A blend without a record
is listed as uncharacterized and not counted in the proton balance. Provisional records are reconstructions from
labels and SDS data, not titrations; each record's `basis` text states what it omits.

## 7. Not modelled

- Gas-transfer kinetics (the 0.90 is not a time).
- Temperature input.
- Complexation and hydrolysis of metals; chelate acid-base chemistry beyond the recorded terms.
- Precipitation: at the 90 % final mix every phase checked is undersaturated (PHREEQC SI: hydroxyapatite -1.2 to
  -2.8, calcite -3.1 to -3.3, gypsum -1.7 to -2.3, amorphous silica -0.5 to -0.8). Before the acid goes in,
  hydroxyapatite is supersaturated in LEAFY-100 (+3.3) and SUCCZ-60 (+2.0); SUCCZ-60-ACID's phosphate comes with
  its acid. Recomputed 2026-11-20 with `benchmark_saved_recipes.run()`; #78's 2026-11-16 figures predate #204-#207.
- Molybdate and polyborate detail; Pitzer or SIT activity models.
- Thiosulfate pairing: the pair balance counts each thiosulfate S as sulfate (#212). No saved recipe doses thiosulfate.
- Storage drift: algae, urea hydrolysis, microbial nitrate use.

## 8. Error

Model against PHREEQC on the saved recipes, target pH 6.0 (fresh / 90 % exchange): model acid -0.60 / -0.25 %
(LEAFY-100), -0.50 / -0.17 % (SUCCZ-60), -0.47 / -0.13 % (SUCCZ-60-ACID); the sweep above gives the other targets.
These are model-against-model gaps. Model against the real tank is unmeasured until Tests 1 and 2.
