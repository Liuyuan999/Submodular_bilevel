# BiGAP

**Bilevel Optimization with Discrete Submodular Lower Levels** · ICLR 2027

Liuyuan Jiang*, Daiyuan Li*, Chen-Chia Chang, Wan-Hsuan Lin, and Lisha Chen<br>
\* Equal contribution

[Paper](https://openreview.net/pdf?id=gvdDKcsWdu) · [OpenReview](https://openreview.net/forum?id=gvdDKcsWdu) · [Project page](https://liuyuan999.github.io/liuyuan-research-site/papers/bigap/) · [Interactive die-boundary demo](https://liuyuan999.github.io/liuyuan-research-site/papers/bigap/#boundary-demo-heading)

BiGAP tunes a continuous design `x` while keeping the lower-level choices `y`
binary. In chip design, `x` can move a boundary or adjust cell locations, and
`y` can assign cells to dies or select gate sizes. BiGAP penalizes the gap to
the best lower-level cost, then averages the penalty over nearby designs to
obtain an outer update. Graph-representable lower objectives use minimum cuts.
The constrained variant solves graph-cut Lagrangian subproblems with multiplier
updates.

## Quick start

Use Python 3.11 or 3.12 and run from the repository root. The example runs two
BiGAP iterations on the bundled OpenROAD `gcd` model, then audits the saved
candidates. The prepared data supports this CPU run without an OpenROAD or
DREAMPlace installation.

```bash
git clone https://github.com/Liuyuan999/Submodular_bilevel.git
cd Submodular_bilevel
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy PyMaxflow

python -m openroad.run train \
  --instance openroad/data/gcd_instance.json \
  --output generated/readme-smoke/gcd-run.json \
  --method bigap --gamma 100 --iterations 2 --time-budget 5 --backend pymaxflow

python -m openroad.run audit \
  --instance openroad/data/gcd_instance.json \
  --run generated/readme-smoke/gcd-run.json \
  --output generated/readme-smoke/gcd-audit.json \
  --backend pymaxflow
```

The first JSON stores the train checkpoints. The audit stores the observed
upper cost, lower cost and reference lower value for the two responses, along
with placement diagnostics. The paper comparisons use the benchmark-specific
selection rules in the linked protocols below.

## Electronic design automation studies

| Study | Continuous design `x` | Binary decisions `y` | Results |
| --- | --- | --- | --- |
| [ISPD98 ibm01](ibm/README.md) | A boundary in a spectral embedding | Assign 12,752 cells to two dies under a cut budget | [Paper comparison](ibm/figures/eda_constrained_certified_all_baselines_mean_n8_300s.pdf) · [Archived runs](ibm/results/final/) |
| [DREAMPlace MMS adaptec1](dreamplace/README.md) | A spatial bias on fixed, prepared cell coordinates | Assign 210,967 movable objects to tiers with cell–macro implications | [Held-out comparison](dreamplace/figures/dreamplace_adaptec1_confirm_50s_mean_linear.pdf) · [Run archive](dreamplace/results_bundle.tar.gz) |
| [OpenROAD gcd](openroad/README.md) | Local placement refinement | Select one of two library sizes for each of 295 gates | [Comparison at γ = 100](openroad/figures/rc_gcd_gamma100_mean_linear.pdf) · [Run archive](openroad/results_bundle.tar.gz) |

The studies evaluate different objectives and protocols. `ibm01` measures
reference partition mismatch with a lower-level residual and a cut-budget
violation term. The DREAMPlace study audits a tier-assignment model with macro
anchors. OpenROAD measures a placement and gate-sizing surrogate. Use each
study’s protocol to interpret its scores or reproduce a timed comparison.

The `Toy_experiment/` folder also includes [smaller EDA and image segmentation
examples](Toy_experiment/README.md).

## Regenerate an archived figure

This example reads the existing OpenROAD audits and regenerates the comparison
for γ = 100 under `generated/openroad-figures/`.

```bash
python -m pip install matplotlib
mkdir -p generated/openroad-archive
tar -xzf openroad/results_bundle.tar.gz -C generated/openroad-archive
python -m openroad.plot \
  --study generated/openroad-archive/results/comparison_300s \
  --output generated/openroad-figures \
  --gamma 100
```

The archives contain audited objective values and checkpoint times. Re-auditing
every candidate’s binary assignments requires the original labels or a fresh run.

## Implementation checks

```bash
python -m pip install matplotlib cma
python -m unittest tests.test_rc_sizing tests.test_macro_benchmark tests.test_mms_gamma_yf
```

These modules check the cut oracles against independent enumeration, check
the gradient calculations, and test how runs and audits select candidates.
Two OpenROAD extraction checks require the optional upstream sources described
in the [OpenROAD protocol](openroad/README.md). The separate
`tests/test_release.py` imports a release packaging helper absent from this
checkout, so run the modules above by name.

## Citation

```bibtex
@inproceedings{jiang2027bigap,
  title     = {Bilevel Optimization with Discrete Submodular Lower Levels},
  author    = {Jiang, Liuyuan and Li, Daiyuan and Chang, Chen-Chia and Lin, Wan-Hsuan and Chen, Lisha},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
