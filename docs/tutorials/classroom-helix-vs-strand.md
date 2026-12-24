# Classroom exercise: what makes a helix a helix?

**For:** instructors of undergraduate biochemistry or structural biology. **Time:** one 45–50 minute session. **Students need:** a web browser. Nothing to install, and no accounts.

Students build the same 40-residue peptide as an α-helix, a β-strand and a polyproline II helix in the [synth-pdb web demo](https://synth-pdb.streamlit.app/). They compare what the validator and the predicted NMR data say about each one, then add random noise to the backbone angles until the helix falls apart.

Every structure is built from a seed, so the same settings give the same structure on every student's screen, and the answer key below matches what they'll see.

## Learning objectives

By the end, students should be able to:

1. Explain how φ/ψ angles determine a secondary structure, and why most combinations are forbidden.
2. Describe how a Ramachandran check flags unrealistic backbones.
3. Relate secondary structure to NMR observables: Cα and Hα chemical shifts and the number of close proton pairs (NOEs).

## Before class

- Open [synth-pdb.streamlit.app](https://synth-pdb.streamlit.app/) a few minutes before the session. The free host sleeps when idle and can take a minute to wake.
- On a phone, the settings are behind the arrow at the top left. A laptop is easier.
- The demo opens on the **40-residue helix**: sequence `MREIILLVATDHYNLTNLYSLLKHYRIPLVVHVSDIKEIR`, seed 42, drift 0. Every part below starts from there.

## Part 1: three shapes from one sequence (10 min)

1. Look at the helix in the viewer. Switch **Colour** to *Secondary structure* to see the coil.
2. Change **Conformation** to `beta` and press **Generate**. Then try `ppii`.
3. For each one, open the **Validation** tab and note the Ramachandran outlier percentage.

**Ask:** The sequence never changed. What did? *(Only the φ/ψ angles: α ≈ −57°/−47°, β ≈ −135°/135°, PPII ≈ −75°/145°.)* Why do all three have 0% outliers? *(All three angle pairs lie in allowed regions of the Ramachandran plot.)*

## Part 2: the NMR fingerprint (15 min)

1. Go back to `alpha`, generate, and open the **NMR data** tab. Download the shifts CSV.
2. Do the same for `beta`.
3. In a spreadsheet, average the **CA** column and the **HA** column for each file. Note the **Restraints** count at the default 5 Å cutoff.

**Ask:** Which conformation has the higher Cα shifts, and which has the higher Hα shifts? *(Helix: Cα higher, Hα lower. Strand: the reverse. This is the basis of the chemical shift index, which NMR spectroscopists use to assign secondary structure from shifts alone.)* Why does the helix have more restraints? *(It's compact: about 60 Å long, against about 126 Å for the strand, so more proton pairs fall within 5 Å of each other.)*

## Part 3: breaking the helix (15 min)

Set **Conformation** to `alpha` and change **Drift (°)**, which adds random noise to every φ and ψ. Generate at 0, 15, 30, 60, 90 and 180. Record the outlier percentage and the number of violations each time, and watch the cartoon.

Splitting this across groups saves time: give each group one drift value and collect the results on the board.

**Ask:** At what drift does the validator start to object? *(Outliers first appear at 30°.)* Why aren't random angles allowed? *(Most φ/ψ combinations push backbone atoms into each other, which is the steric clash that the Ramachandran plot summarizes.)* Why do the violations peak around 60° rather than at 180°? *(Counts depend on which atoms happen to collide, not only on how random the angles are. The outlier percentage is the better measure.)*

## Part 4, optional: edge cases (5 min)

Pick **Stress test: polyproline helix** in **Start from**. The validator reports no violations, but the **Notes** list 17 close contacts between proline rings and the backbone. **Ask:** Why is proline a "helix breaker"? *(Its side chain is bonded back to its own backbone nitrogen, so it has no N–H to hydrogen-bond and its ring crowds the turn before it.)*

## Answer key

From synth-pdb 2.6.0, the version the demo runs. Default sequence, seed 42. Shifts and restraints are averaged over all 40 residues.

| Settings | Ramachandran outliers | Violations | Mean Cα (ppm) | Mean Hα (ppm) | Restraints (5 Å) | End-to-end length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha | 0.0% | 0 | 60.4 | 4.03 | 3,050 | 59.8 Å |
| beta | 0.0% | 0 | 56.0 | 4.86 | 2,231 | 126.3 Å |
| ppii | 0.0% | 0 | 57.5 | 4.37 | 2,014 | 118.8 Å |
| alpha, drift 15° | 0.0% | 0 | 60.4 | 4.00 | 3,102 | 54.6 Å |
| alpha, drift 30° | 13.2% | 8 | 60.3 | 4.04 | 3,335 | 45.6 Å |
| alpha, drift 60° | 50.0% | 35 | 58.4 | 4.27 | 4,333 | 33.9 Å |
| alpha, drift 90° | 52.6% | 31 | 57.9 | 4.34 | 3,995 | 24.0 Å |
| alpha, drift 180° | 63.2% | 26 | 57.4 | 4.41 | 2,938 | 30.4 Å |

The demo doesn't show end-to-end length. It's here for discussion: about 1.5 Å per residue for the helix and 3.2 Å for the strand. Students who know Python can measure it from the downloaded PDB file.

If the demo later moves to a newer synth-pdb release, these values may shift slightly. The patterns won't.

## Variations

- **Different numbers per group:** give each group its own seed, so they compare trends rather than copy values.
- **Mixed structure:** enter `1-15:alpha,16-19:typeI,20-40:beta` in **Per-region structure** to build a helix, a β-turn and a strand in one chain, then find each region in the CSV from its shifts.
- **From the command line:** the **Reproduce** tab shows the `synth-pdb` command for whatever is on screen, for students moving on to the [interactive notebooks](../tutorial-catalog.md).

## Caveat for students

These are idealized model structures, built from fixed angles. Real proteins bend, breathe and pack against each other, and the predicted shifts are estimates. The exercise teaches the relationships, not the exact values a spectrometer would record.
