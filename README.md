<p align="center">
  <img src="assets/app.png" width="96" alt="Materials Screening Studio icon">
</p>

<h1 align="center">Materials Screening Studio</h1>

<p align="center">
  <b>ML-accelerated DFT pre-screening &amp; auto-stabilization of crystal structures</b><br>
  MACE / CHGNet universal potentials Â· phonopy Â· ASE Â· pymatgen Â· Materials Project
</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-3.0.0-7c3aed">
  <img alt="platform" src="https://img.shields.io/badge/platform-Windows%2010%2F11-0078d4">
  <img alt="python" src="https://img.shields.io/badge/python-3.10--3.12-3776ab">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-16a34a">
</p>

![Dashboard](docs/dashboard-stable-H8MgScTi2.png)

## Why

A DFT phonon calculation (for example in CASTEP) of a 40-atom hydride can take days.
Many candidate structures turn out to be dynamically or thermally unstable, so that time
is wasted. Materials Screening Studio runs the same stability checks in **minutes** with
universal machine-learning interatomic potentials. You only send the promising, already
pre-relaxed structures to DFT.

## What it does

Open a crystal structure (CIF / POSCAR / extended XYZ). The program then:

| Step | Method | Result |
|---|---|---|
| 1. Relaxation | FIRE â†’ BFGS, cell + ions, optional symmetry lock | relaxed structure, energy, space group |
| 2. Dynamic stability | phonopy finite displacements, â‰¥10 Ã… supercell | phonon DOS, minimum frequency, soft modes |
| 3. Thermal stability | Langevin ML molecular dynamics, â‰¥8 Ã… cell | stability score, drift, bond ratio, H mobility |
| 4. Mechanical stability | full 6Ã—6 elastic tensor | Born criteria, B, G, E, Î½, Pugh ratio |
| 5. Thermodynamic stability | Materials Project phase diagram, MP2020 corrections | E_hull, decomposition products |
| 6. DFT hand-off | CASTEP advisor | ready-to-run `.cell` / `.param` files, methods paragraph |

**Auto-Stabilize** follows the imaginary phonon modes in both directions, uses commensurate
supercells, and anneals and quenches thermally unstable structures. A new structure is
accepted **only if it is more stable** than the current one.

### Highlights
- Several universal ML potentials: **MACE-MPA-0** (default), MACE-MP-0b3, MACE-OMAT-0, MACE-MP-0 and CHGNet.
- Dark, modern Tkinter interface with a dashboard, an interactive 3D structure viewer, publication-quality plots, a CASTEP advisor and an activity log.
- The Materials Project API key is entered **once**. It is stored encrypted with Windows DPAPI and is never written in plain text.
- Exports: CIF, JSON / Markdown / TXT reports, CASTEP input, plots and a workflow flowchart.
- The installer includes the ML models, so it works offline. It also has a headless `--selftest` mode for build verification.

## Install (users)

Download `Setup_MaterialsScreeningStudio_v3.0.0.exe` from the
[**Releases**](../../releases) page and run it. You do not need Python.

A free Materials Project API key (only needed for E_hull) is available at
<https://next-gen.materialsproject.org/api>.

## Run from source

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main_app.py
```

## Build the installer

```powershell
build_and_package.bat
```

The script:
1. creates a build environment
2. downloads the MACE models (`prefetch_models.py`)
3. freezes the app with PyInstaller
4. packages it with Inno Setup into `installer_output\`

> **Note:** On Python 3.12.0, `MaterialsScreeningStudio.spec` works around a CPython bug.
> In that version `code.replace()` breaks PEP 709 inlined comprehensions, which made the
> frozen scipy and torch fail.

## Project structure

```
main_app.py                    GUI (dashboard, 3D viewer, plots, CASTEP advisor, log)
studio_core.py                 physics engine: relax, phonons, ML-MD, elastic, hull, auto-stabilize
studio_config.py               settings and DPAPI-encrypted API-key storage
prefetch_models.py             downloads the MACE models for an offline installer
MaterialsScreeningStudio.spec  PyInstaller build definition
rthook_spglib.py               runtime hook for the bundled spglib DLLs
installer.iss                  Inno Setup script
build_and_package.bat          one-click build
```

## Scientific note

ML potentials are a **pre-screening** tool. Different potentials can disagree on soft
modes, especially for hydrides. Always confirm the final candidates with DFT; the
built-in CASTEP advisor prepares those inputs.

## Author

**Riad Mahamud Piash** Â· [Portfolio](https://rmpiash3.github.io) Â· [GitHub](https://github.com/rmpiash3)

## License

[MIT](LICENSE)
