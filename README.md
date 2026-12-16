# EISForge ⚡

![Version](https://img.shields.io/badge/version-v0.3.0-blue?style=flat-square)
![Python](https://img.shields.io/badge/python-3.9%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20649692-blue?style=flat-square)
![CI](https://github.com/Hj1308/EISforge/actions/workflows/ci.yml/badge.svg?style=flat-square)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat-square&logo=streamlit)](https://eisforge-app.streamlit.app/)

**🌐 Try it now (no install):** [eisforge-app.streamlit.app](https://eisforge-app.streamlit.app/)

**EISForge — Catalyst-Aware Electrochemistry Analysis Toolkit, v0.3.0**  
Author: [Hoda Jafari](https://github.com/Hj1308) | Affiliation: CCERCI | MIT License | First published: May 2026

> **Looking for surface area & pore analysis (BET/BJH)?**  
> → See [BET_analyser](https://github.com/Hj1308/BET_analyser)  
> **Looking for catalyst kinetics & ODS analysis?**  
> → See [CatLab-Tools](https://github.com/Hj1308/CatLab-Tools)

---

## What is EISForge?

A Streamlit-based web application and Python API for **automated electrochemical analysis** of the **Alcohol Oxidation Reaction (AOR)**.  
Designed for PhD-level electrocatalysis research — covers CV, LSV, EIS, ECSA, Koutecký–Levich, and batch reproducibility.  
EISForge adapts its diagnostics to the **catalyst family** and **electrolyte chemistry**, ensuring peer-review-defensible results.

| Catalyst Family | Supported Electrolytes |
|---|---|
| `noble_metal` (Pt, Pd, Au…) | Acidic: H₂SO₄, HClO₄, HCl |
| `alloy` (PtRu, PdAu…) | Alkaline: KOH, NaOH |
| `metal_oxide` (RuO₂, IrO₂…) | Neutral buffers |
| `carbon_material` / metal-free | Custom pH environments |

---

## 🚀 Quick Start

```bash
git clone https://github.com/Hj1308/EISforge.git
cd EISforge
pip install -e .
streamlit run app.py
```

With ML dependencies:
```bash
pip install -e ".[ml]"
```

With development tools:
```bash
pip install -e ".[dev]"
```

---

## 📑 Modules

| Module | Technique | Key Outputs |
|---|---|---|
| **CV Analyzer** | Cyclic Voltammetry | Eₒₙₛₑₜ, peak position/height, ECSA, iR-corrected potentials |
| **LSV Analyzer** | Linear Sweep Voltammetry | Tafel slope, η₁₀/η₅₀/η₁₀₀, j₀, mass activity, specific activity |
| **EIS Analyzer** | Impedance Spectroscopy | Rₛ, R_ct, CPE, Nyquist/Bode plots, K–K validation |
| **ECSA Calculator** | Multi-scan-rate CV | Double-layer capacitance, electrochemically active surface area |
| **Koutecký–Levich** | Rotating disk LSV | Electron-transfer number, diffusion-limited current |
| **Batch Analyzer** | CV / LSV / EIS | Mean ± SD over n ≥ 3 replicates, reproducibility scoring |
| **EIS–CV Correlator** | Cross-technique | R_ct ↔ peak current correlation, activity–impedance maps |
| **Scan-Rate Kinetics** | Multi-rate CV | b-value (log I – log ν), Randles–Ševčík linearity, mechanism (diffusion/adsorption/mixed) |
| **Chronoamperometry** | i–t hold | Current retention (%), steady-state current, initial drop — descriptive stability |

---

## 📈 Cyclic Voltammetry (CV)

- Onset potential (Eₒₙₛₑₜ), oxidation peak position and height
- iR-corrected potentials (`E_corr = E − I·Rₛ`)
- Double-layer capacitance and ECSA workflow
- Catalyst-aware peak assignment (alcohol oxidation vs. oxide formation)
- Batch CV (n ≥ 3) with mean ± standard deviation

**Python API:**

```python
from eisforge.analysis.cv_analyzer import CVAnalyzer, ElectrolyteInfo

analyzer = CVAnalyzer(
    scan_rate=50,                      # mV/s
    electrode_area=0.0707,             # cm² (3 mm disk)
    ecsa=0.55,                         # cm², e.g. from H-UPD; not the geometric area
    catalyst_type="noble_metal",
    electrolyte=ElectrolyteInfo("alkaline", "KOH", 1.0),
)
E, I = CVAnalyzer.load_csv("sample_cv.csv")
result = analyzer.analyze(E, I, r_s_ohms=3.2)

print(result.ecsa, "cm²")
print(result.e_onset, "V vs. RHE")
```

---

## 📉 Linear Sweep Voltammetry (LSV) & Tafel Analysis

- **Tafel slope** from the activation-controlled region (auto-selected, see *Methodology*)
- Onset potential, overpotentials at η₁₀, η₅₀, η₁₀₀ (mA·cm⁻²)
- Limiting current, half-wave potential (E₁/₂)
- Mass activity (A·mg⁻¹) and specific activity (A·cm⁻²_ECSA)
- Optional exchange current density j₀ (requires `equilibrium_potential`)
- Koutecký–Levich: electron-transfer number n
- Batch LSV (n ≥ 3) reproducibility statistics

**Python API:**

```python
from eisforge.analysis.lsv_analyzer import LSVAnalyzer, ElectrolyteInfo

analyzer = LSVAnalyzer(
    scan_rate=5,                       # mV/s — use ≤5 for reliable Tafel
    electrode_area=0.0707,             # cm² (3 mm disk)
    catalyst_type="carbon_material",
    electrolyte=ElectrolyteInfo("acidic", "H2SO4", 0.5),
    equilibrium_potential=None,        # provide E_eq to compute a true j₀
)
E, I = LSVAnalyzer.load_csv("my_lsv.csv")
result = analyzer.analyze(E, I, r_s_ohms=20.0)

print(result.tafel_slope, "mV/dec",
      "| R² =", result.tafel_r_squared,
      "| warnings:", result.tafel_warnings)
```

---

## 🔬 Electrochemical Impedance Spectroscopy (EIS)

- Equivalent-circuit (CNLS) fitting via `impedance` library
- **Robust fitting** — optional Huber IRLS re-weighting (`robust=True`):
  stray points are automatically down-weighted, ZView-like tolerance
  without deleting data
- **Smooth fit overlay** — fitted model rendered on 400 log-spaced
  frequencies (continuous curve, not segments between data points)
- **Multi-model circuit suggestion** — candidate circuits fitted and
  ranked by AICc (Burnham & Anderson convention)
- **Rule-based physical interpretation** — deterministic report of Rₛ,
  per-arc effective capacitance (Brug), time constants, NDR /
  pseudo-inductive / Warburg fingerprints, and fit-quality assessment
- **C_dl from EIS** — per-area effective capacitance (μF/cm²) for direct
  comparison with multi-scan-rate CV values
- **Excel export** — multi-sheet .xlsx (Summary, Fit_Parameters, Data,
  Fit_Curve) ready for Origin/Excel manuscript figures
- **Kramers–Kronig validation** (causality, linearity, stationarity) — every
  fit is reported with its K–K verdict, recorded in-session and in the Excel
  export; validation is diagnostic and never blocks fitting
- Charge-transfer resistance (R_ct), solution resistance (Rₛ) — R₀ is
  auto-linked to the iR-compensation field in the CV/LSV tabs
- Low-frequency **pseudo-inductive / NDR** circuit topologies for alcohol
  electrooxidation (adsorbed-intermediate relaxation), incl. negative
  faradaic resistance fitting
- Interactive Nyquist and Bode plots (Plotly)
- EIS–CV cross-technique correlation

---

## 📐 Methodology Notes

> **Read this before reporting numbers in a manuscript.**

- **Tafel slope** — linear fit of `E vs log₁₀(j)` in the **activation-controlled branch only** (above Eₒₙₛₑₜ, below the current peak). Auto-selects the lowest-slope linear window. Results are flagged when: slope > 120 mV·dec⁻¹, window < 1 decade, R² < 0.99, or window approaches the current peak. Manual override: `auto_tafel_region=False`, `tafel_current_range=(j_min, j_max)`.

- **Exchange current density j₀** — reported **only** when `equilibrium_potential` is provided; obtained by extrapolating the Tafel line to η = 0. Extrapolation to Eₒₙₛₑₜ is physically incorrect and is **never** reported as j₀.

- **Scan rate** — Tafel analysis is most reliable at **≤ 5 mV·s⁻¹**; higher rates inflate the apparent slope via capacitive contribution.

- **iR correction** — always supply `r_s_ohms` (from EIS high-frequency intercept) to obtain corrected onset and Tafel values.

- **ECSA** — estimated from double-layer capacitance (Cdl) via multi-scan-rate CV in the non-Faradaic window, or from H/CO underpotential deposition for noble metals.

- **Kramers–Kronig** — every EIS fit is accompanied by a K–K validation verdict, reported alongside the fitted parameters and carried into the Excel export; validation is diagnostic and does not block fitting.

---

## ⚖ Comparison with Other Open-Source EIS Tools

| Capability | **EISForge** | impedance.py | pyimpspec | DearEIS |
|---|---|---|---|---|
| CNLS equivalent-circuit fitting | ✅ | ✅ | ✅ | ✅ |
| Kramers–Kronig validation | ✅ | ✅ | ✅ | ✅ |
| Robust (outlier-tolerant) fitting | ✅ Huber IRLS | ❌ | ❌ | ❌ |
| Multi-model ranking (AICc) | ✅ | ❌ | ⚠ (χ² only) | ⚠ |
| Rule-based physical interpretation | ✅ | ❌ | ❌ | ❌ |
| CV / LSV / Tafel in the same tool | ✅ | ❌ | ❌ | ❌ |
| Koutecky–Levich analysis | ✅ | ❌ | ❌ | ❌ |
| AOR pseudo-inductive / NDR circuits | ✅ | ⚠ manual | ⚠ manual | ⚠ manual |
| Web UI (no code required) | ✅ Streamlit | ❌ | ❌ | ✅ desktop |
| Ivium IDF parser | ✅ | ❌ | ❌ | ❌ |
| Excel export of fits | ✅ | ❌ | ⚠ CSV | ✅ |

*impedance.py is used internally by EISForge for circuit evaluation — the
comparison refers to what each tool offers out of the box. pyimpspec and
DearEIS additionally offer DRT analysis, which EISForge now also provides
(Tikhonov-regularized DRT in the EIS tab).*

---

## 🔌 Supported Instruments / Formats

| Instrument | File Format | Parser |
|---|---|---|
| Gamry Instruments | `.DTA` | `gamry_parser.py` |
| BioLogic Science Instruments | `.mpt`, `.mpr` | `biologic_parser.py` |
| Ivium Technologies | `.idf` | `ivium_parser.py` |
| Generic / custom | `.csv`, `.tsv` | `generic_csv_parser.py` |

All parsers share automatic unit handling (A / mA / µA / nA) and multi-instrument detection.

---

## 🤖 ML Module — EIS-GPT

EISForge includes a **physics-informed Transformer** for automated equivalent-circuit topology prediction from raw impedance spectra.

```
eisforge/ml/eis_gpt/
├── transformer.py            # Multi-head self-attention model architecture
├── tokenizer.py              # Impedance spectrum → token sequence
├── physics_loss.py           # Kramers–Kronig + causality constraints in loss
├── aor_dataset_generator.py  # Synthetic AOR training data generation
└── eis_cv_correlator.py      # EIS ↔ CV cross-modal correlation
```

**Training:** no training script is shipped yet; the model is untrained and its predictions are
not meaningful.

> ⚠️ Requires optional ML dependencies: `pip install -e ".[ml]"`  
> ⚠️ Pre-trained weights are in development — see Roadmap.

---

## 📚 Knowledge Base

The `eisforge/knowledge/` module contains a curated, literature-guided scientific layer encoding parameter priors for **21 electrochemical systems** (105 catalyst variants), compiled from 28 cited sources, with a companion table of 195 surveyed papers (151 with a DOI) in `eisforge/knowledge/data/reviews/review.html`. It supports catalyst-aware interpretation rules, electrochemical diagnostics, and context-aware analysis across all EISForge modules.

> This knowledge layer is an original contribution of EISForge. If your research uses EISForge diagnostics, interpretation outputs, or any results derived from this knowledge base, please cite EISForge accordingly (see **Citation and Attribution** below).

---

## 🧪 Testing

```bash
# Run full test suite
pytest

# With coverage report
pytest --cov=eisforge --cov-report=term-missing
```

| Test File | Covers |
|---|---|
| `tests/test_eis_fitting.py` | Impedance math for Randles & R-C circuits (analytic, no eisforge imports) |
| `tests/test_validators.py` | Kramers–Kronig validation (Voigt/linKK, non-blocking) |
| `tests/test_koutecky_levich.py` | Koutecký–Levich analyzer (`C_mol_cm3` override) |
| `tests/test_eis_interpreter.py` | Rule-based EIS interpretation |
| `tests/test_suggestion_engine.py` | AICc multi-model circuit ranking |
| `tests/test_inductive_aor.py` | Pseudo-inductive / NDR circuits |
| `tests/test_scan_rate_analyzer.py` | Scan-rate kinetics (b-value, Randles–Ševčík) |
| `tests/test_ca_analyzer.py` | Chronoamperometry stability metrics |
| `tests/test_ecsa.py` | ECSA / double-layer capacitance |
| `tests/test_batch_analyzer.py` | Batch statistics & reproducibility |
| `tests/test_parsers.py` | Multi-instrument file parsers |

CI runs automatically on every push via [GitHub Actions](https://github.com/Hj1308/EISforge/actions).

---

## 🗂 Repository Structure

```
EISforge/
├── app.py                        # Streamlit web application (9 tabs)
├── pages/                        # Extra Streamlit pages: band_edge, batch_eis, litbase_review
├── eisforge/
│   ├── analysis/                 # cv, lsv, ecsa, koutecky_levich, scan_rate, ca, drt,
│   │                             # kk_validator, eis_interpreter, eis_cv_correlator,
│   │                             # band_edge_calculator, batch_analyzer, multi_technique
│   ├── catalogs/                 # circuit_models, suggestion_engine (AICc ranking)
│   ├── core/                     # analyzer, fitter (CNLS), preprocessor, validators,
│   │                             # batch_fitter, batch_eis_fitter
│   ├── data/                     # cv_data (CVData: sweeps, blank subtraction), physical properties
│   ├── parsers/                  # ivium, gamry, biologic, generic_csv (+ base_parser)
│   ├── ml/
│   │   ├── eis_gpt/              # Physics-informed Transformer (untrained)
│   │   └── uncertainty/          # Bootstrap, MC dropout, active learning
│   ├── knowledge/                # Literature-guided knowledge base (21 systems)
│   ├── litbase/                  # Literature comparison database (schema, extraction, data/)
│   ├── standards/                # Carbon reference standards
│   ├── utils/
│   └── visualization/            # Theme tokens
├── tests/                        # pytest suite; tests/data holds a real sample .idf
├── examples/
├── paper.md                      # JOSS manuscript
├── paper.bib
├── CITATION.cff
└── pyproject.toml
```

---

## 🔗 Related Repositories

| Repo | Purpose |
|---|---|
| [CatLab-Tools](https://github.com/Hj1308/CatLab-Tools) | ODS kinetics, TOF/TON, reusability analysis |
| [BET_analyser](https://github.com/Hj1308/BET_analyser) | BET, BJH, T-Plot, isotherm & hysteresis |
| [sem-particle-analyzer](https://github.com/Hj1308/sem-particle-analyzer) | SEM particle sizing |
| [Raman-analysis](https://github.com/Hj1308/Raman-analysis) | Raman spectroscopy toolkit |

---

## 📌 Citation and Attribution

> ⚠️ **Citation is requested.** If you use EISForge — including its analysis modules, curated `knowledge/` resources, or any derived outputs — in publications, theses, reports, presentations, or other software, please cite the repository and the associated Zenodo record.

```bibtex
@software{jafari2026eisforge,
  author       = {Jafari, Hoda},
  title        = {EISForge: A Catalyst-Aware Electrochemistry Analysis Toolkit},
  year         = {2026},
  doi          = {10.5281/zenodo.20649692},
  publisher    = {Zenodo},
  url          = {https://github.com/Hj1308/EISforge},
  version      = {0.3.0},
  affiliation  = {CCERCI},
  note         = {Automated CV / LSV / EIS analysis for the alcohol oxidation reaction}
}
```

**DOI (all versions — cite this):** [10.5281/zenodo.20649692](https://doi.org/10.5281/zenodo.20649692)  
**DOI (this release, v0.3.0):** [10.5281/zenodo.21209400](https://doi.org/10.5281/zenodo.21209400)

A `CITATION.cff` file is included for automatic citation parsing by GitHub and Zenodo.

---

## 🗺 Roadmap

| Feature | Status |
|---|---|
| CV / LSV / EIS analysis engine | ✅ Implemented |
| Batch processing (n ≥ 3) | ✅ Implemented |
| Multi-instrument parsers (Gamry, BioLogic, Ivium) | ✅ Implemented |
| Kramers–Kronig validation (diagnostic, non-blocking) | ✅ Implemented |
| Koutecký–Levich analysis | ✅ Implemented |
| EIS-GPT Transformer model architecture | ✅ Implemented |
| Robust (Huber IRLS) CNLS fitting | ✅ Implemented |
| AICc multi-model circuit suggestion | ✅ Implemented |
| Rule-based EIS interpretation | ✅ Implemented |
| Excel export of EIS results | ✅ Implemented |
| Scan-rate kinetics (b-value, Randles–Ševčík) | ✅ Implemented |
| Chronoamperometry (i–t stability) tab | ✅ Implemented |
| Live web demo (Streamlit Cloud) | ✅ Implemented |
| Pre-trained EIS-GPT model weights | 🔬 In development (v0.4) |
| DRT (distribution of relaxation times) | ✅ Implemented |
| PyPI package release | 📋 Planned |

---

## License

MIT — free to use, modify, and distribute. **Citation is requested** for any academic or research use (see Citation and Attribution above).

