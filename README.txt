Materials Screening Studio v3.0
ML-accelerated DFT pre-screening & auto-stabilization
======================================================================

WHAT IT DOES
  Open a crystal structure (CIF / POSCAR / extended XYZ) and the program
    1. relaxes it with a universal ML potential (cell + ions, optional symmetry lock)
    2. computes phonons (phonopy)        -> dynamic stability
    3. runs ML molecular dynamics        -> thermal stability (+ H mobility)
    4. computes the full elastic tensor  -> Born mechanical stability, B, G, E, nu
    5. compares with Materials Project   -> energy above hull (MP2020-corrected)
    6. recommends CASTEP settings and writes ready-to-run .cell / .param files
  If the structure is unstable, Auto-Stabilize follows the imaginary phonon modes
  to a stable structure (only accepted if it is really more stable).

ML POTENTIALS (new generation)
  MACE-MPA-0 (default, recommended), MACE-MP-0b3, MACE-OMAT-0, MACE-MP-0, CHGNet 0.3.0

FILES
  main_app.py                 GUI (dashboard, 3D viewer, plots, CASTEP advisor, log)
  studio_core.py              physics engine (no GUI code)
  studio_config.py            settings + encrypted API-key storage
  prefetch_models.py          downloads the MACE models so the installer works offline
  MaterialsScreeningStudio.spec, rthook_spglib.py   PyInstaller build files
  installer.iss               Inno Setup installer script
  build_and_package.bat       one-click build
  requirements.txt            Python dependencies
  assets\app.ico, app.png     application icon
  CHANGELOG.txt               all fixes and new features in v3.0

BUILD THE INSTALLER (developer PC)
  1. Python 3.10-3.12 (64-bit) is needed. If it is missing, the script installs the
     bundled python-3.12.0-amd64.exe (from this folder or the parent folder) for you.
  2. Double-click build_and_package.bat  (first build downloads ~2-3 GB, 15-30 min).
  3. Result: installer_output\Setup_MaterialsScreeningStudio_v3.0.0.exe
     Portable app without installer: dist\MaterialsScreeningStudio\

RUN FROM SOURCE (optional)
  py -3.12 -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  .venv\Scripts\python.exe main_app.py

MATERIALS PROJECT API KEY  (enter once - remembered forever)
  * On first start a dialog asks for the key (or use Tools > Settings, Ctrl+,).
  * Click "Save Key". It is encrypted with Windows DPAPI and stored in
      %APPDATA%\MaterialsScreeningStudio\settings.json
    Only the same Windows user on the same PC can decrypt it. It is loaded
    automatically every time - you never type it again (it also survives
    re-installs / upgrades).
  * "Test Connection" checks the key online. "Remove" deletes it.
  * Free key: https://next-gen.materialsproject.org/api  (Dashboard > API key)
  * No key? Everything works except E_hull.

SHORTCUTS
  Ctrl+O open | F5 run | F6 auto-stabilize | Esc stop | Ctrl+S save CIF
  Ctrl+, settings | F1 guide

NOTES
  * GPU: the PyPI build of PyTorch for Windows is CPU-only. For an NVIDIA GPU install
    the CUDA build of torch into .build_venv before building (see pytorch.org).
  * Logs: %APPDATA%\MaterialsScreeningStudio\logs\app.log
  * ML results are a pre-screen. Always confirm final candidates with DFT.
