# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Materials Screening Studio v3.0
import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs

HERE = os.path.abspath(SPECPATH)

# CPython 3.12.0 bug (fixed in 3.12.1): code.replace() drops the "hidden" flag of variables
# used by inlined comprehensions (PEP 709). PyInstaller calls code.replace() on every module
# to anonymise co_filename, which breaks modules such as scipy.stats._distn_infrastructure
# ("name 'obj' is not defined") and torch._numpy._ufuncs ("name 'name' is not defined").
# On 3.12.0 skip that cosmetic rewrite so the bytecode stays exactly as CPython compiled it.
if sys.version_info[:3] == (3, 12, 0):
    import PyInstaller.building.utils as _pyi_utils
    import PyInstaller.archive.writers as _pyi_writers

    def _keep_code_object(code_object, filename):
        return code_object

    _pyi_utils.replace_filename_in_code_object = _keep_code_object
    _pyi_writers.replace_filename_in_code_object = _keep_code_object
    print("NOTE: Python 3.12.0 detected - PyInstaller co_filename rewrite disabled (CPython bug workaround)")

datas = []
binaries = []
hiddenimports = [
    "studio_core",
    "studio_config",
    "spglib",
    "phonopy",
    "phonopy.api_phonopy",
    "phonopy.structure.atoms",
    "pymatgen.core",
    "pymatgen.io.ase",
    "pymatgen.io.cif",
    "pymatgen.symmetry.analyzer",
    "pymatgen.analysis.phase_diagram",
    "pymatgen.entries.computed_entries",
    "pymatgen.entries.compatibility",
    "mp_api",
    "mp_api.client",
    "emmet.core",
    "ase.constraints",
    "ase.filters",
    "ase.md.langevin",
    "e3nn",
    "e3nn.o3",
    "mace",
    "mace.calculators",
    "mace.calculators.foundations_models",
    "chgnet",
    "chgnet.model.dynamics",
    "matplotlib.backends.backend_tkagg",
]

for pkg in ["phonopy", "spglib", "pymatgen", "mp_api", "emmet", "monty", "e3nn", "ase",
            "mace", "chgnet", "matscipy", "opt_einsum", "opt_einsum_fx", "torch_ema"]:
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

for extra_pkg in ["spglib", "phonopy"]:
    try:
        binaries += collect_dynamic_libs(extra_pkg)
    except Exception:
        pass

# delvewheel-repaired wheels (spglib, numpy, scipy, pandas, ...) keep their private DLLs in
# site-packages\<pkg>.libs and load them from exactly that folder name -> bundle every *.libs dir.
try:
    import spglib as _spg
    _site = os.path.dirname(os.path.dirname(os.path.abspath(_spg.__file__)))
    for _libs in sorted(os.listdir(_site)):
        _full = os.path.join(_site, _libs)
        if _libs.endswith(".libs") and os.path.isdir(_full):
            for _f in os.listdir(_full):
                if _f.lower().endswith(".dll"):
                    binaries.append((os.path.join(_full, _f), _libs))
except Exception as _exc:
    print("WARNING: could not scan *.libs folders:", _exc)

# conda-style environments keep extra DLLs in Library\bin
conda_bin = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(conda_bin):
    for fname in os.listdir(conda_bin):
        if fname.lower().endswith(".dll"):
            binaries.append((os.path.join(conda_bin, fname), "."))

# application assets (icon) and pre-downloaded ML models (prefetch_models.py)
for sub in ("assets", "models"):
    src = os.path.join(HERE, sub)
    if os.path.isdir(src):
        for fname in os.listdir(src):
            full = os.path.join(src, fname)
            if os.path.isfile(full):
                datas.append((full, sub))

icon_file = os.path.join(HERE, "assets", "app.ico")

a = Analysis(
    ["main_app.py"],
    pathex=[HERE],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[os.path.join(HERE, "rthook_spglib.py")],
    excludes=["PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "notebook", "jupyter_client"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MaterialsScreeningStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file if os.path.isfile(icon_file) else None,
    version=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MaterialsScreeningStudio",
)
