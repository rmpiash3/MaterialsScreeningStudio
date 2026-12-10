"""
studio_core.py - physics engine of Materials Screening Studio v3.0

Pure computation, no GUI code: every public function can run in a worker thread
(or from a script).  Long loops call ``check_cancel`` so the GUI "Stop" button
takes effect within one optimizer / MD step / force call.

Workflow
  1. Structure reading & validation (CIF / POSCAR / extxyz, disorder detection)
  2. ML relaxation   : FIRE -> BFGS on a FrechetCellFilter, real fmax convergence,
                       optional FixSymmetry to keep the space group
  3. Phonons         : phonopy finite displacements, automatic supercell (>= 10 A),
                       residual-force subtraction, length-based q-mesh, Gamma
                       acoustic modes excluded from the stability test
  4. ML-MD screen    : Langevin NVT on a >= 8 A supercell, COM-corrected drift,
                       bond-collapse ratio, energy drift, separate H mobility
  5. Elastic tensor  : full 6x6 C_ij from +-strain stress (relaxed ions for small
                       cells), Born stability = positive-definite C, VRH moduli
  6. E_hull          : Materials Project GGA/GGA+U hull with MP2020 corrections
                       applied to the ML energy (Matbench-Discovery protocol)
  7. Auto-stabilization: soft-mode following at commensurate q (+/- directions,
                       mass-weighted eigenvectors), MD anneal & quench, candidates
                       ranked so a worse structure can never replace the input
  8. CASTEP advisor  : ready-to-run .cell / .param files
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers, chemical_symbols, covalent_radii
from ase.data.colors import jmol_colors
from ase.filters import FrechetCellFilter
from ase.io import read as ase_read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS, FIRE
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

try:
    from ase.constraints import FixSymmetry
except ImportError:  # pragma: no cover - older ASE
    try:
        from ase.spacegroup.symmetrize import FixSymmetry
    except ImportError:
        FixSymmetry = None

__all__ = [
    "MODEL_CATALOG", "DEFAULT_MODEL", "JobParams", "JobCancelled", "ScreeningResult",
    "detect_compute_device", "load_calculator", "read_structure", "structure_overview",
    "run_screening", "run_stabilization", "test_mp_api_key", "flowchart_nodes",
    "covalent_radii", "atomic_numbers", "jmol_colors", "neighbor_list",
]

ProgressFn = Callable[[Optional[float], str], None]
LogFn = Callable[[str, str], None]


# =============================================================================
# Model catalogue (new-generation universal ML potentials)
# =============================================================================
@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str             # "mace" | "chgnet"
    mace_name: Optional[str]
    description: str
    mp_compatible: bool     # energies on the Materials Project GGA/GGA+U scale?
    fallback: Optional[str] = None


MODEL_CATALOG: Dict[str, ModelSpec] = {
    "MACE-MPA-0": ModelSpec(
        "MACE-MPA-0", "MACE-MPA-0  (medium, 2025) - recommended", "mace", "medium-mpa-0",
        "Newest MACE foundation model trained on MPtrj + sAlex. Best overall accuracy for "
        "energies, forces and phonons; energies on the MP scale, so E_hull is meaningful.",
        True, "medium",
    ),
    "MACE-MP-0b3": ModelSpec(
        "MACE-MP-0b3", "MACE-MP-0b3  (medium)", "mace", "medium-0b3",
        "Improved MACE-MP-0 release with better phonons and high-pressure behaviour. "
        "MP-compatible energies.",
        True, "medium",
    ),
    "MACE-OMAT-0": ModelSpec(
        "MACE-OMAT-0", "MACE-OMAT-0  (medium)", "mace", "medium-omat-0",
        "Trained on OMat24 (far-from-equilibrium data): excellent forces, phonons and MD. "
        "Its energies are NOT on the MP scale - E_hull is approximate.",
        False, "medium",
    ),
    "MACE-MP-0": ModelSpec(
        "MACE-MP-0", "MACE-MP-0  (medium, classic)", "mace", "medium",
        "Original 2023 MACE-MP-0 medium model. Reliable reference, MP-compatible energies.",
        True, None,
    ),
    "CHGNet": ModelSpec(
        "CHGNet", "CHGNet 0.3.0  (fast, magnetic-aware)", "chgnet", None,
        "Crystal Hamiltonian graph network with magnetic moments; fastest option for large "
        "cells and transition-metal oxides. MP-compatible energies.",
        True, None,
    ),
}
DEFAULT_MODEL = "MACE-MPA-0"

# Materials Project (MPRelaxSet) Hubbard U values, applied only with O or F present
MP_U_VALUES = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}


# =============================================================================
# Job parameters, cancellation, progress helpers
# =============================================================================
@dataclass
class JobParams:
    model_key: str = DEFAULT_MODEL
    device: str = "cpu"
    fmax: float = 0.01                 # eV/A (forces) - also applied to cell DOF
    max_relax_steps: int = 600
    keep_symmetry: bool = True
    phonon_tol_thz: float = -0.05      # min frequency above this -> dynamically stable
    do_aimd: bool = True
    aimd_temp_k: float = 300.0
    aimd_steps: int = 1000
    do_elastic: bool = True
    do_hull: bool = True
    api_key: str = ""


class JobCancelled(Exception):
    """Raised inside worker code when the user presses Stop."""


def check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled("Stopped by user")


class _Span:
    """Maps a sub-task's local progress [0, 1] into a global [lo, hi] window."""

    def __init__(self, callback: Optional[ProgressFn], lo: float = 0.0, hi: float = 1.0):
        self.callback = callback
        self.lo = lo
        self.hi = hi

    def sub(self, lo: float, hi: float) -> "_Span":
        width = self.hi - self.lo
        return _Span(self.callback, self.lo + width * lo, self.lo + width * hi)

    def __call__(self, frac: Optional[float], text: str):
        if self.callback is None:
            return
        if frac is None:
            self.callback(None, text)
        else:
            frac = min(1.0, max(0.0, float(frac)))
            self.callback(self.lo + (self.hi - self.lo) * frac, text)


def _noop_log(level, msg):
    return None


# =============================================================================
# Device & calculators
# =============================================================================
def detect_compute_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _resource_dirs():
    dirs = []
    if getattr(sys, "frozen", False):
        dirs.append(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)))
        dirs.append(os.path.dirname(sys.executable))
    dirs.append(os.path.dirname(os.path.abspath(__file__)))
    return dirs


def bundled_model_path(mace_name: str) -> Optional[str]:
    """Return a model file shipped with the installer (models/manifest.json), if any."""
    for base in _resource_dirs():
        manifest = os.path.join(base, "models", "manifest.json")
        if not os.path.isfile(manifest):
            continue
        try:
            with open(manifest, "r", encoding="utf-8") as fh:
                mapping = json.load(fh)
        except (OSError, ValueError):
            continue
        fname = mapping.get(mace_name) if isinstance(mapping, dict) else None
        if fname:
            path = os.path.join(base, "models", fname)
            if os.path.isfile(path):
                return path
    return None


_CALC_CACHE: Dict[Tuple[str, str], Tuple[object, str]] = {}


def load_calculator(model_key: str, device: str, log: LogFn = _noop_log):
    """Return (ase_calculator, human_readable_model_label). Cached per model/device."""
    spec = MODEL_CATALOG.get(model_key, MODEL_CATALOG[DEFAULT_MODEL])
    cache_key = (spec.key, device)
    if cache_key in _CALC_CACHE:
        return _CALC_CACHE[cache_key]

    if spec.family == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        calc = CHGNetCalculator(use_device=device)
        result = (calc, "CHGNet 0.3.0")
    else:
        from mace.calculators import mace_mp
        names = [spec.mace_name] + ([spec.fallback] if spec.fallback else [])
        result = None
        last_err = None
        for name in names:
            source = bundled_model_path(name) or name
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    calc = mace_mp(model=source, device=device, default_dtype="float64")
                if name == spec.mace_name:
                    label = spec.key + " (medium)"
                else:
                    label = f"MACE-MP-0 medium (fallback - '{spec.mace_name}' not available)"
                    log("warn", f"Model '{spec.mace_name}' could not be loaded ({last_err}); "
                                f"using MACE-MP-0 medium instead. Upgrade mace-torch for the newer model.")
                result = (calc, label)
                break
            except Exception as exc:  # unknown model name / download error
                last_err = exc
        if result is None:
            raise RuntimeError(
                f"Could not load MACE model '{spec.mace_name}'. The first use downloads the "
                f"model, so an internet connection is required. Details: {last_err}"
            )
    _CALC_CACHE[cache_key] = result
    return result


# =============================================================================
# Structure I/O & descriptors
# =============================================================================
STRUCTURE_FILETYPES = [
    ("Crystal structures", "*.cif *.mcif *.vasp *.poscar POSCAR* CONTCAR* *.xyz *.extxyz"),
    ("CIF files", "*.cif"),
    ("VASP POSCAR", "*.vasp POSCAR* CONTCAR*"),
    ("All files", "*.*"),
]

_SG_FIXES = [
    (re.compile(r"(?im)^(\s*_(?:space_group|symmetry)[_.](?:it_number|int_tables_number)\s+)"
                r"(?:0|'0'|\"0\"|\?|\.)\s*$"), r"\g<1>1"),
    (re.compile(r"(?im)^(\s*_(?:space_group[_.]name_h-m_alt|symmetry_space_group_name_h-m)\s+)"
                r"(?:0|'0'|\"0\"|\?|\.)\s*$"), r"\g<1>'P 1'"),
]


def _pmg_to_atoms(struct: Structure) -> Atoms:
    if not struct.is_ordered:
        raise ValueError(
            "Disordered structure (partial site occupancies). Generate an ordered supercell "
            "first (e.g. VESTA, Supercell program or pymatgen OrderDisorderedStructureTransformation)."
        )
    return AseAtomsAdaptor.get_atoms(struct)


def _validate_atoms(atoms: Atoms) -> Atoms:
    if atoms is None or len(atoms) == 0:
        raise ValueError("The file contains no atoms.")
    if atoms.cell.rank < 3 or abs(atoms.get_volume()) < 1.0:
        raise ValueError("A 3D periodic unit cell is required (cell missing or degenerate).")
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.pbc = True
    atoms.calc = None
    if len(atoms) > 1:
        _, _, dists = neighbor_list("ijd", atoms, 0.5)
        if len(dists):
            raise ValueError(
                f"Atoms closer than 0.5 A were found (shortest {float(np.min(dists)):.2f} A). "
                "This usually means duplicated or partially occupied sites."
            )
    atoms.wrap()
    return atoms


def read_structure(path: str) -> Tuple[Atoms, str]:
    """Read and validate a crystal structure. Returns (atoms, reader_name)."""
    ext = os.path.splitext(path)[1].lower()
    is_cif = ext in (".cif", ".mcif")

    def via_pmg(p):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _pmg_to_atoms(Structure.from_file(p))

    def via_ase(p):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ase_read(p, index=0, format="cif" if is_cif else None)

    readers = [("pymatgen", via_pmg), ("ASE", via_ase)] if is_cif else [("ASE", via_ase), ("pymatgen", via_pmg)]
    errors = []
    for name, reader in readers:
        try:
            return _validate_atoms(reader(path)), name
        except Exception as exc:
            if "Disordered structure" in str(exc):
                raise
            errors.append(f"{name}: {exc}")

    if is_cif:  # repair common broken space-group tags, then retry
        with open(path, "r", encoding="latin-1") as fh:
            text = fh.read()
        for pattern, repl in _SG_FIXES:
            text = pattern.sub(repl, text)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".cif", encoding="latin-1", delete=False) as fh:
                fh.write(text)
                tmp = fh.name
            for name, reader in readers:
                try:
                    return _validate_atoms(reader(tmp)), name + " (repaired CIF tags)"
                except Exception as exc:
                    errors.append(f"{name} (repaired): {exc}")
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    raise ValueError("Could not read the structure file:\n  " + "\n  ".join(errors))


def spacegroup_info(atoms: Atoms, symprec: float = 1e-2) -> Tuple[str, int, str]:
    try:
        sga = SpacegroupAnalyzer(AseAtomsAdaptor.get_structure(atoms), symprec=symprec)
        return sga.get_space_group_symbol(), int(sga.get_space_group_number()), sga.get_crystal_system()
    except Exception:
        return "undetermined", 0, "unknown"


def sg_label(info: Tuple[str, int, str]) -> str:
    symbol, number, _ = info
    return f"{symbol} (#{number})" if number else "undetermined"


def hydrogen_capacity(atoms: Atoms) -> Optional[dict]:
    symbols = atoms.get_chemical_symbols()
    n_h = symbols.count("H")
    if n_h == 0:
        return None
    total_mass = float(np.sum(atoms.get_masses()))
    h_mass = n_h * atomic_masses[atomic_numbers["H"]]
    vol = float(atoms.get_volume())
    return {
        "n_H": n_h,
        "gravimetric_wt_pct": 100.0 * h_mass / total_mass,
        "volumetric_g_per_L": h_mass / vol * 1660.539 if vol > 1e-6 else 0.0,  # amu/A^3 -> g/L
    }


def density_g_cm3(atoms: Atoms) -> float:
    return float(np.sum(atoms.get_masses())) * 1.66053907 / float(atoms.get_volume())


def recommend_model(atoms: Atoms) -> Tuple[str, str]:
    elements = set(atoms.get_chemical_symbols())
    if len(atoms) > 200:
        return "CHGNet", "Large cell (>200 atoms): CHGNet is the fastest bundled model."
    if elements & {"H", "Li", "Be", "B"}:
        return "MACE-MPA-0", "Hydrogen / light elements: MACE-MPA-0 gives the most accurate forces and phonons."
    return "MACE-MPA-0", "MACE-MPA-0 is the most accurate bundled universal potential (MP-compatible energies)."


def structure_overview(atoms: Atoms) -> dict:
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    sg = spacegroup_info(atoms)
    rec_key, rec_reason = recommend_model(atoms)
    return {
        "formula": atoms.get_chemical_formula(mode="hill"),
        "reduced_formula": AseAtomsAdaptor.get_structure(atoms).composition.reduced_formula,
        "n_atoms": len(atoms),
        "elements": sorted(set(atoms.get_chemical_symbols())),
        "spacegroup": sg_label(sg),
        "crystal_system": sg[2],
        "lattice": (a, b, c, alpha, beta, gamma),
        "volume": float(atoms.get_volume()),
        "density": density_g_cm3(atoms),
        "hydrogen": hydrogen_capacity(atoms),
        "recommended_model": rec_key,
        "recommendation_reason": rec_reason,
    }


def perpendicular_heights(atoms: Atoms) -> np.ndarray:
    cell = np.asarray(atoms.cell.array, dtype=float)
    vol = abs(np.linalg.det(cell))
    return np.array([vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)])


def auto_supercell(atoms: Atoms, target: float = 10.0, max_atoms: int = 400) -> List[int]:
    """Smallest diagonal supercell whose perpendicular widths reach `target` A."""
    heights = perpendicular_heights(atoms)
    t = float(target)
    while True:
        mult = [max(1, int(math.ceil(t / h - 1e-6))) for h in heights]
        if len(atoms) * int(np.prod(mult)) <= max_atoms or t <= 4.0:
            return mult
        t -= 0.5


def mesh_numbers(atoms: Atoms, length: float = 48.0, nmin: int = 4, nmax: int = 32) -> List[int]:
    """Gamma-centred, even q-mesh from a real-space length (phonopy convention)."""
    rec = np.asarray(atoms.cell.reciprocal(), dtype=float)  # rows, no 2*pi
    out = []
    for blen in np.linalg.norm(rec, axis=1):
        n = max(nmin, min(nmax, int(math.ceil(length * blen))))
        out.append(n + (n % 2))
    return out


# =============================================================================
# 1) Relaxation
# =============================================================================
@dataclass
class RelaxResult:
    atoms: Atoms
    energy: float
    energy_per_atom: float
    converged: bool
    steps: int
    fmax_final: float
    max_stress_gpa: float
    symmetry_constrained: bool
    fmax_target: float


def relax_structure(atoms: Atoms, calc, fmax: float = 0.01, max_steps: int = 600,
                    relax_cell: bool = True, keep_symmetry: bool = False,
                    cancel=None, progress: Optional[ProgressFn] = None,
                    label: str = "Relaxation") -> RelaxResult:
    work = atoms.copy()
    work.set_constraint()
    work.calc = calc
    sym_used = False
    if keep_symmetry and FixSymmetry is not None:
        try:
            work.set_constraint(FixSymmetry(work, symprec=1e-3))
            sym_used = True
        except Exception:
            work.set_constraint()

    target = FrechetCellFilter(work) if relax_cell else work
    coarse_steps = max(30, max_steps // 3)
    plan = [("FIRE", FIRE, max(0.05, 5.0 * fmax), coarse_steps), ("BFGS", BFGS, fmax, max_steps)]
    total_budget = coarse_steps + max_steps
    done = 0
    for name, cls, tol, nmax in plan:
        opt = cls(target, logfile=None)
        for _ in opt.irun(fmax=tol, steps=nmax):
            check_cancel(cancel)
            done += 1
            if progress is not None and done % 2 == 0:
                progress(min(0.98, done / total_budget), f"{label}: {name} step {done}")

    forces = target.get_forces()
    fmax_final = float(np.sqrt((forces ** 2).sum(axis=1)).max()) if len(forces) else 0.0
    energy = float(work.get_potential_energy())
    max_stress = 0.0
    if relax_cell:
        try:
            max_stress = float(np.max(np.abs(work.get_stress(voigt=True)))) / units.GPa
        except Exception:
            max_stress = float("nan")
    out = work.copy()
    out.set_constraint()
    out.calc = None
    out.wrap()
    if progress is not None:
        progress(1.0, f"{label}: done ({done} steps, fmax={fmax_final:.4f} eV/A)")
    return RelaxResult(out, energy, energy / len(out), fmax_final <= fmax * 1.0001, done,
                       fmax_final, max_stress, sym_used, fmax)


# =============================================================================
# 2) Phonons
# =============================================================================
@dataclass
class PhononResult:
    supercell: List[int]
    mesh: List[int]
    n_displacements: int
    min_freq: float              # THz, Gamma acoustic modes excluded
    min_q: List[float]
    gamma_acoustic_min: float
    max_freq: float
    frequency_points: np.ndarray
    total_dos: np.ndarray
    stable: bool
    tolerance: float
    thermal: Optional[dict]
    phonon: object = field(repr=False, default=None)


def _phonopy_atoms(atoms: Atoms) -> PhonopyAtoms:
    return PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=np.asarray(atoms.cell.array),
                        scaled_positions=atoms.get_scaled_positions())


def _phonopy_to_ase(ph_atoms) -> Atoms:
    return Atoms(symbols=list(ph_atoms.symbols), cell=np.asarray(ph_atoms.cell),
                 scaled_positions=np.asarray(ph_atoms.scaled_positions), pbc=True)


def _mesh_data(phonon):
    try:
        mesh = phonon.mesh
        return np.asarray(mesh.qpoints), np.asarray(mesh.frequencies)
    except Exception:
        pass
    getter = getattr(phonon, "get_mesh_dict", None)
    data = getter() if callable(getter) else phonon.mesh_dict
    return np.asarray(data["qpoints"]), np.asarray(data["frequencies"])


def _total_dos_data(phonon):
    try:
        tdos = phonon.total_dos
        return np.asarray(tdos.frequency_points), np.asarray(tdos.dos)
    except Exception:
        data = phonon.get_total_dos_dict()
        return np.asarray(data["frequency_points"]), np.asarray(data["total_dos"])


def _is_gamma(q) -> bool:
    q = np.asarray(q, dtype=float)
    return bool(np.allclose(q - np.round(q), 0.0, atol=1e-8))


def freqs_and_eigvecs_at_q(phonon, q):
    """Frequencies (THz) and eigenvectors (columns) at a single q-point."""
    q = np.asarray(q, dtype=float)
    try:
        freqs, eigvecs = phonon.get_frequencies_with_eigenvectors(q)
        return np.asarray(freqs), np.asarray(eigvecs)
    except Exception:
        dm = phonon.dynamical_matrix
        dm.run(q)
        evals, evecs = np.linalg.eigh(dm.dynamical_matrix)
        freqs = np.sqrt(np.abs(evals)) * np.sign(evals) * phonon.unit_conversion_factor
        return freqs, evecs


def run_phonons(atoms: Atoms, calc, tolerance: float = -0.05, cancel=None,
                progress: Optional[ProgressFn] = None, label: str = "Phonons",
                max_supercell_atoms: int = 400, temperature: float = 300.0) -> PhononResult:
    supercell = auto_supercell(atoms, target=10.0, max_atoms=max_supercell_atoms)
    phonon = Phonopy(_phonopy_atoms(atoms), supercell_matrix=np.diag(supercell), primitive_matrix=None)
    phonon.generate_displacements(distance=0.01, is_plusminus="auto")
    displaced = phonon.supercells_with_displacements
    n_disp = len(displaced)

    # residual forces of the perfect supercell (removes ML noise / imperfect relaxation)
    perfect = _phonopy_to_ase(phonon.supercell)
    perfect.calc = calc
    f0 = perfect.get_forces().copy()

    forces = []
    for idx, sc in enumerate(displaced, 1):
        check_cancel(cancel)
        if progress is not None:
            progress(0.85 * idx / max(1, n_disp),
                     f"{label}: force set {idx}/{n_disp} ({len(perfect)}-atom {supercell[0]}x{supercell[1]}x{supercell[2]} supercell)")
        sc_atoms = _phonopy_to_ase(sc)
        sc_atoms.calc = calc
        forces.append(sc_atoms.get_forces() - f0)

    check_cancel(cancel)
    phonon.forces = np.array(forces)
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()

    mesh = mesh_numbers(atoms)
    if progress is not None:
        progress(0.9, f"{label}: {mesh[0]}x{mesh[1]}x{mesh[2]} q-mesh and DOS")
    phonon.run_mesh(mesh, is_gamma_center=True)
    qpoints, freqs = _mesh_data(phonon)

    masked = np.array(freqs, dtype=float, copy=True)
    gamma_acoustic = []
    for i, q in enumerate(qpoints):
        if _is_gamma(q):
            # the 3 acoustic modes are the ones closest to 0 THz - NOT simply the 3 lowest,
            # otherwise a genuinely unstable optical mode at Gamma would be hidden
            order = np.argsort(np.abs(masked[i]))
            gamma_acoustic.extend(masked[i, order[:3]].tolist())
            masked[i, order[:3]] = np.nan
    flat_idx = int(np.nanargmin(masked))
    iq, ib = np.unravel_index(flat_idx, masked.shape)
    min_freq = float(masked[iq, ib])
    min_q = [float(x) for x in qpoints[iq]]

    phonon.run_total_dos()
    fpts, dos = _total_dos_data(phonon)

    stable = min_freq > tolerance
    thermal = None
    if stable:
        try:
            phonon.run_thermal_properties(temperatures=[float(temperature)])
            tp = phonon.get_thermal_properties_dict()
            thermal = {
                "temperature_K": float(tp["temperatures"][0]),
                "free_energy_kJ_mol": float(tp["free_energy"][0]),
                "entropy_J_K_mol": float(tp["entropy"][0]),
                "heat_capacity_J_K_mol": float(tp["heat_capacity"][0]),
            }
        except Exception:
            thermal = None

    if progress is not None:
        progress(1.0, f"{label}: done (min freq {min_freq:.3f} THz)")
    return PhononResult(
        supercell=list(supercell), mesh=list(mesh), n_displacements=n_disp,
        min_freq=min_freq, min_q=min_q,
        gamma_acoustic_min=float(min(gamma_acoustic)) if gamma_acoustic else 0.0,
        max_freq=float(np.nanmax(freqs)), frequency_points=fpts, total_dos=dos,
        stable=stable, tolerance=tolerance, thermal=thermal, phonon=phonon,
    )


def commensurate_multiples(q, max_mult: int = 4) -> List[int]:
    out = []
    for comp in np.asarray(q, dtype=float):
        chosen = None
        for s in range(1, max_mult + 1):
            if abs(comp * s - round(comp * s)) < 1e-4:
                chosen = s
                break
        out.append(chosen if chosen is not None else 2)
    return out


def softest_mode(phonon_res: PhononResult, n_atoms: int):
    """Softest mode among q in {0, 1/2}^3 plus the mesh minimum q (if commensurate)."""
    phonon = phonon_res.phonon
    q_list = [np.array(q, dtype=float) for q in itertools.product([0.0, 0.5], repeat=3)]
    mesh_q = np.array(phonon_res.min_q, dtype=float)
    if not any(np.allclose(mesh_q, q) for q in q_list):
        mult = commensurate_multiples(mesh_q)
        if all(abs(c * s - round(c * s)) < 1e-4 for c, s in zip(mesh_q, mult)):
            q_list.append(mesh_q)
    best = None
    for q in q_list:
        freqs, eigvecs = freqs_and_eigvecs_at_q(phonon, q)
        order = np.argsort(freqs)
        if _is_gamma(q):
            if len(order) <= 3:
                continue          # single-atom cell: only acoustic modes at Gamma
            band = order[3]       # skip the three acoustic modes
        else:
            band = order[0]
        freq = float(freqs[band])
        if best is None or freq < best[0]:
            best = (freq, q, np.asarray(eigvecs[:, band]).reshape(n_atoms, 3))
    return best


def displace_along_mode(atoms: Atoms, q, eigvec, amplitude: float, sign: int = 1) -> Atoms:
    """Commensurate supercell displaced along a phonon mode (mass-weighted eigenvector)."""
    mult = commensurate_multiples(q)
    sc = atoms.repeat(mult)  # ASE: block of all atoms per lattice translation
    n = len(atoms)
    u_unit = np.asarray(eigvec) / np.sqrt(atoms.get_masses())[:, None]
    frac_in_unit = sc.get_scaled_positions(wrap=False) * np.array(mult, dtype=float)
    phase = np.exp(2j * np.pi * frac_in_unit @ np.asarray(q, dtype=float))
    u = np.tile(u_unit, (len(sc) // n, 1)) * phase[:, None]
    disp = u.real if np.linalg.norm(u.real) >= np.linalg.norm(u.imag) else u.imag
    disp = disp - disp.mean(axis=0)
    peak = float(np.max(np.linalg.norm(disp, axis=1)))
    if peak > 1e-9:
        sc.positions = sc.positions + disp * (sign * amplitude / peak)
    return sc


# =============================================================================
# 3) ML molecular dynamics (thermal pre-screen)
# =============================================================================
@dataclass
class AIMDResult:
    temperature: float
    steps: int
    timestep_fs: float
    sim_ps: float
    supercell: List[int]
    n_atoms: int
    score: float
    stable: bool
    level: str
    max_host_disp: float
    max_h_disp: Optional[float]
    min_bond_ratio: float
    energy_drift: float
    mean_temperature: float
    rmsd_by_element: Dict[str, float]
    h_mobile: bool
    trace: Dict[str, np.ndarray]
    final_atoms: Atoms = field(repr=False, default=None)

    def summary(self) -> str:
        h_part = f", H max disp {self.max_h_disp:.2f} A" if self.max_h_disp is not None else ""
        return (f"ML-MD {self.temperature:.0f} K, {self.sim_ps:.2f} ps on {self.n_atoms} atoms: "
                f"score {self.score:.0f}% - {self.level} [host max disp {self.max_host_disp:.2f} A{h_part}, "
                f"min bond ratio {self.min_bond_ratio:.2f}, E drift {1000 * self.energy_drift:+.1f} meV/atom]")


def run_aimd(atoms: Atoms, calc, temperature: float = 300.0, steps: int = 1000, cancel=None,
             progress: Optional[ProgressFn] = None, seed: int = 7, label: str = "ML-MD") -> AIMDResult:
    mult = auto_supercell(atoms, target=8.0, max_atoms=200)
    md = atoms.repeat(mult)
    md.calc = calc
    n = len(md)
    symbols = np.array(md.get_chemical_symbols())
    is_h = symbols == "H"
    has_host = bool((~is_h).any())
    host = ~is_h if has_host else np.ones(n, dtype=bool)
    track_h = bool(is_h.any()) and has_host
    dt = 0.5 if is_h.any() else 1.0
    rc = covalent_radii[md.get_atomic_numbers()]
    pair_cut = float(2.0 * rc.max())

    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(md, temperature_K=temperature, rng=rng)
    Stationary(md)
    dyn = Langevin(md, dt * units.fs, temperature_K=temperature, friction=0.01 / units.fs,
                   fixcm=True, logfile=None, rng=rng)

    init = md.get_positions().copy()
    trace = {k: [] for k in ("time_ps", "host_disp", "h_disp", "bond_ratio", "e_pot", "temperature")}
    sample_every = max(1, steps // 200)
    report_every = max(1, steps // 60)

    def record(step):
        disp = md.get_positions() - init
        disp -= disp.mean(axis=0)
        norms = np.linalg.norm(disp, axis=1)
        i_idx, j_idx, dists = neighbor_list("ijd", md, pair_cut)
        ratio = float(np.min(dists / (rc[i_idx] + rc[j_idx]))) if len(dists) else 1.0
        trace["time_ps"].append(step * dt / 1000.0)
        trace["host_disp"].append(float(norms[host].max()))
        trace["h_disp"].append(float(norms[is_h].max()) if track_h else np.nan)
        trace["bond_ratio"].append(min(ratio, 1.0))
        trace["e_pot"].append(float(md.get_potential_energy()) / n)
        trace["temperature"].append(float(md.get_temperature()))

    record(0)
    for step in range(1, steps + 1):
        check_cancel(cancel)
        dyn.run(1)
        if step % sample_every == 0 or step == steps:
            record(step)
        if progress is not None and (step % report_every == 0 or step == steps):
            progress(step / steps, f"{label}: step {step}/{steps} at {temperature:.0f} K ({n} atoms)")

    tr = {k: np.asarray(v, dtype=float) for k, v in trace.items()}
    final_disp = md.get_positions() - init
    final_disp -= final_disp.mean(axis=0)
    sq = np.sum(final_disp ** 2, axis=1)
    rmsd = {el: float(np.sqrt(np.mean(sq[symbols == el]))) for el in sorted(set(symbols))}

    e = tr["e_pot"]
    m = len(e)
    q = max(1, m // 4)
    early = e[m // 4: max(m // 4 + 1, m // 2)]
    drift = float(np.mean(e[-q:]) - np.mean(early)) if m > 4 else 0.0
    max_host = float(np.max(tr["host_disp"]))
    max_h = float(np.nanmax(tr["h_disp"])) if track_h else None
    min_ratio = float(np.min(tr["bond_ratio"]))

    score = 100.0
    if min_ratio < 0.55:
        score -= 45
    elif min_ratio < 0.65:
        score -= 20
    if max_host > 2.0:
        score -= 40
    elif max_host > 1.2:
        score -= 20
    elif max_host > 0.8:
        score -= 8
    if drift < -0.05:
        score -= 25
    elif drift < -0.02:
        score -= 10
    score = float(max(0.0, min(100.0, score)))
    stable = score >= 70.0 and min_ratio >= 0.55 and max_host <= 1.5
    h_mobile = bool(track_h and max_h is not None and max_h > 1.5 and max_host <= 1.2)

    if score >= 85:
        level = "High chance (framework thermally stable)"
    elif score >= 70:
        level = "Good chance (minor thermal distortion)"
    elif score >= 45:
        level = "Moderate chance (verify with longer AIMD)"
    else:
        level = "Low chance (thermal distortion / bond collapse)"

    final_atoms = md.copy()
    final_atoms.calc = None
    final_atoms.wrap()
    return AIMDResult(
        temperature=float(temperature), steps=int(steps), timestep_fs=dt, sim_ps=steps * dt / 1000.0,
        supercell=list(mult), n_atoms=n, score=score, stable=stable, level=level,
        max_host_disp=max_host, max_h_disp=max_h, min_bond_ratio=min_ratio, energy_drift=drift,
        mean_temperature=float(np.mean(tr["temperature"][len(tr["temperature"]) // 4:])),
        rmsd_by_element=rmsd, h_mobile=h_mobile, trace=tr, final_atoms=final_atoms,
    )


# =============================================================================
# 4) Elastic tensor
# =============================================================================
@dataclass
class ElasticResult:
    C: np.ndarray                 # 6x6, GPa (Voigt)
    eigenvalues: np.ndarray
    born_stable: bool
    K_V: float
    K_R: float
    K_H: float
    G_V: float
    G_R: float
    G_H: float
    E: float
    nu: float
    pugh: float
    A_U: float
    relaxed_ions: bool

    def summary(self) -> str:
        tag = "Born criteria satisfied" if self.born_stable else "Born criteria VIOLATED"
        duct = "ductile" if self.pugh > 1.75 else "brittle"
        return (f"Elastic ({tag}): B={self.K_H:.1f} GPa, G={self.G_H:.1f} GPa, E={self.E:.1f} GPa, "
                f"B/G={self.pugh:.2f} ({duct}), nu={self.nu:.3f}, A_U={self.A_U:.2f}")


_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def elastic_tensor(atoms: Atoms, calc, delta: float = 0.005, fmax: float = 0.01, cancel=None,
                   progress: Optional[ProgressFn] = None, label: str = "Elastic") -> ElasticResult:
    relax_ions = 1 < len(atoms) <= 64
    cell0 = np.asarray(atoms.cell.array, dtype=float)
    C = np.zeros((6, 6))
    job = 0
    for j, (a, b) in enumerate(_VOIGT):
        stresses = []
        for sgn in (1.0, -1.0):
            check_cancel(cancel)
            job += 1
            if progress is not None:
                progress(job / 12.0, f"{label}: strain {job}/12" + (" (relaxing ions)" if relax_ions else ""))
            eps = np.zeros((3, 3))
            if a == b:
                eps[a, a] = sgn * delta
            else:
                eps[a, b] = eps[b, a] = sgn * delta / 2.0   # engineering shear strain = delta
            strained = atoms.copy()
            strained.set_cell(cell0 @ (np.eye(3) + eps).T, scale_atoms=True)
            strained.calc = calc
            if relax_ions:
                opt = BFGS(strained, logfile=None)
                for _ in opt.irun(fmax=fmax, steps=200):
                    check_cancel(cancel)
            stresses.append(np.asarray(strained.get_stress(voigt=True), dtype=float))
        C[:, j] = (stresses[0] - stresses[1]) / (2.0 * delta)
    C = 0.5 * (C + C.T) / units.GPa
    eig = np.linalg.eigvalsh(C)
    born = bool(np.min(eig) > 0.0)

    K_V = ((C[0, 0] + C[1, 1] + C[2, 2]) + 2.0 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9.0
    G_V = ((C[0, 0] + C[1, 1] + C[2, 2]) - (C[0, 1] + C[0, 2] + C[1, 2])
           + 3.0 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15.0
    try:
        S = np.linalg.inv(C)
        K_R = 1.0 / ((S[0, 0] + S[1, 1] + S[2, 2]) + 2.0 * (S[0, 1] + S[0, 2] + S[1, 2]))
        G_R = 15.0 / (4.0 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4.0 * (S[0, 1] + S[0, 2] + S[1, 2])
                      + 3.0 * (S[3, 3] + S[4, 4] + S[5, 5]))
    except np.linalg.LinAlgError:
        K_R = G_R = float("nan")
    K_H = 0.5 * (K_V + K_R)
    G_H = 0.5 * (G_V + G_R)
    denom = 3.0 * K_H + G_H
    E = 9.0 * K_H * G_H / denom if abs(denom) > 1e-9 else float("nan")
    nu = (3.0 * K_H - 2.0 * G_H) / (2.0 * denom) if abs(denom) > 1e-9 else float("nan")
    pugh = K_H / G_H if abs(G_H) > 1e-9 else float("inf")
    A_U = 5.0 * G_V / G_R + K_V / K_R - 6.0 if (G_R and K_R and np.isfinite(G_R) and np.isfinite(K_R)) else float("nan")
    return ElasticResult(C=C, eigenvalues=eig, born_stable=born, K_V=K_V, K_R=K_R, K_H=K_H,
                         G_V=G_V, G_R=G_R, G_H=G_H, E=E, nu=nu, pugh=pugh, A_U=A_U,
                         relaxed_ions=relax_ions)


# =============================================================================
# 5) Convex hull vs. Materials Project
# =============================================================================
@dataclass
class HullResult:
    e_above_hull: Optional[float] = None          # eV/atom, signed (negative = below MP hull)
    formation_energy: Optional[float] = None      # eV/atom
    decomposition: str = ""
    status: str = ""
    method: str = ""
    known_polymorphs: str = ""
    n_entries: int = 0
    warning: str = ""
    error: str = ""

    def summary(self) -> str:
        if self.error:
            return f"E_hull: not available ({self.error})"
        text = (f"E_hull = {self.e_above_hull:+.4f} eV/atom - {self.status}; "
                f"E_form = {self.formation_energy:.4f} eV/atom; decomposes to {self.decomposition}")
        return text


def _mprester(api_key):
    from mp_api.client import MPRester
    try:
        return MPRester(api_key, mute_progress_bars=True)
    except TypeError:
        return MPRester(api_key)


def test_mp_api_key(api_key: str) -> Tuple[bool, str]:
    api_key = (api_key or "").strip()
    if not api_key:
        return False, "No key entered."
    try:
        with _mprester(api_key) as mpr:
            docs = mpr.materials.summary.search(material_ids=["mp-149"], fields=["material_id"])
        if docs:
            return True, "Key is valid - Materials Project responded."
        return False, "Connected, but no data was returned."
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "nauthor" in msg or "API key" in msg:
            return False, "The key was rejected by Materials Project (invalid or revoked)."
        return False, f"Could not reach Materials Project: {msg[:160]}"


def _mp_parameters(elements: List[str]) -> dict:
    elems = set(elements)
    hubbard = bool(elems & {"O", "F"}) and bool(elems & set(MP_U_VALUES))
    if hubbard:
        return {"run_type": "GGA+U", "is_hubbard": True,
                "hubbards": {el: MP_U_VALUES.get(el, 0.0) for el in elems}}
    return {"run_type": "GGA", "is_hubbard": False, "hubbards": {}}


def compute_hull(atoms: Atoms, energy: float, api_key: str, model_spec: ModelSpec,
                 cancel=None, progress: Optional[ProgressFn] = None) -> HullResult:
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.entries.computed_entries import ComputedEntry, ComputedStructureEntry

    if not api_key:
        return HullResult(error="no Materials Project API key saved (Settings > API key)")
    check_cancel(cancel)
    if progress is not None:
        progress(0.1, "E_hull: downloading competing phases from Materials Project")
    structure = AseAtomsAdaptor.get_structure(atoms)
    elements = sorted({str(el) for el in structure.composition.elements})
    try:
        with _mprester(api_key) as mpr:
            try:
                entries = mpr.get_entries_in_chemsys(
                    elements, additional_criteria={"thermo_types": ["GGA_GGA+U"]})
            except TypeError:
                entries = mpr.get_entries_in_chemsys(elements)
    except Exception as exc:
        return HullResult(error=f"Materials Project query failed: {str(exc)[:140]}")
    check_cancel(cancel)
    if not entries:
        return HullResult(error="no Materials Project entries for this chemical system")
    if progress is not None:
        progress(0.6, f"E_hull: building phase diagram from {len(entries)} MP entries")

    method = "MP2020-corrected ML energy vs. MP GGA/GGA+U hull"
    user_entry = None
    try:
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
        try:
            compat = MaterialsProject2020Compatibility(check_potcar=False)
        except TypeError:
            compat = MaterialsProject2020Compatibility()
        cse = ComputedStructureEntry(structure, energy, parameters=_mp_parameters(elements),
                                     entry_id="screened-candidate")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            user_entry = compat.process_entry(cse)
    except Exception:
        user_entry = None
    pd_entries = list(entries)
    if user_entry is None:
        method = "uncorrected energies on both sides (MP2020 correction not applicable)"
        pd_entries = [ComputedEntry(e.composition, e.uncorrected_energy, entry_id=e.entry_id) for e in entries]
        user_entry = ComputedEntry(structure.composition, energy, entry_id="screened-candidate")

    try:
        pdiag = PhaseDiagram(pd_entries)
        decomp, e_hull = pdiag.get_decomp_and_e_above_hull(user_entry, allow_negative=True)
        e_form = float(pdiag.get_form_energy_per_atom(user_entry))
    except Exception as exc:
        return HullResult(error=f"phase diagram failed: {str(exc)[:140]}", n_entries=len(entries))

    parts = sorted(decomp.items(), key=lambda kv: -kv[1]) if isinstance(decomp, dict) else []
    decomp_str = " + ".join(f"{frac:.2f} {ent.composition.reduced_formula}" for ent, frac in parts) or "-"
    e_hull = float(e_hull)
    if e_hull <= 0.001:
        status = "on / below the MP hull (thermodynamically stable)"
    elif e_hull <= 0.05:
        status = "near hull - likely synthesizable (metastable)"
    elif e_hull <= 0.10:
        status = "metastable"
    else:
        status = "above hull (thermodynamically unstable)"

    reduced = structure.composition.reduced_formula
    polys = []
    for ent in pd_entries:
        if ent.composition.reduced_formula == reduced:
            try:
                polys.append((pdiag.get_e_above_hull(ent), str(ent.entry_id)))
            except Exception:
                pass
    polys.sort()
    known = ", ".join(f"{eid} ({eh * 1000:.0f} meV/atom)" for eh, eid in polys[:3]) or "none in MP"
    warning = "" if model_spec.mp_compatible else (
        f"{model_spec.key} energies are not on the MP GGA/GGA+U scale - treat E_hull as qualitative.")
    if progress is not None:
        progress(1.0, "E_hull: done")
    return HullResult(e_above_hull=e_hull, formation_energy=e_form, decomposition=decomp_str,
                      status=status, method=method, known_polymorphs=known,
                      n_entries=len(entries), warning=warning)


# =============================================================================
# 6) CASTEP (Materials Studio) advisor
# =============================================================================
MAGNETIC_SPIN = {"V": 2.0, "Cr": 3.0, "Mn": 5.0, "Fe": 4.0, "Co": 3.0, "Ni": 2.0,
                 "Ce": 1.0, "Nd": 3.0, "Sm": 5.0, "Eu": 7.0, "Gd": 7.0, "Tb": 6.0, "Dy": 5.0}
ANION_LIKE = {"N", "O", "F", "S", "Cl", "Se", "Br", "I", "Te", "P", "As"}
NONMETALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se",
             "Br", "Kr", "Sb", "Te", "I", "Xe"}


@dataclass
class CastepAdvice:
    table: List[Tuple[str, str]]
    summary: str
    cell_text: str
    param_text: str


def castep_advice(atoms: Atoms, phonon_stable: bool, aimd_stable: bool, temperature: float,
                  phonon_supercell: List[int]) -> CastepAdvice:
    symbols = atoms.get_chemical_symbols()
    elems = set(symbols)
    rec = np.asarray(atoms.cell.reciprocal(), dtype=float)
    kgrid = [max(1, int(math.ceil(np.linalg.norm(b) / 0.03))) for b in rec]
    k_str = " x ".join(str(k) for k in kgrid)

    if elems & {"O", "F"}:
        ecut = 600
    elif elems & {"N", "C", "B", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Ti", "V", "Zn"}:
        ecut = 550
    elif elems & {"H", "Li", "Be"}:
        ecut = 500
    else:
        ecut = 450

    magnetic = sorted(elems & set(MAGNETIC_SPIN))
    spin = bool(magnetic)
    # metallic guess: contains a metal and no anion-forming element (Si, Ge, C, B... stay semiconductors)
    metallic = bool(elems - NONMETALS) and not (elems & ANION_LIKE)
    tight = (not phonon_stable) or (not aimd_stable)
    has_h = "H" in elems
    md_dt = 0.5 if has_h else 1.0

    geom = ("BFGS, full cell + ions | E 5.0e-6 eV/atom, F 0.005 eV/A, stress 0.02 GPa, disp 5.0e-4 A"
            if tight else
            "BFGS, full cell + ions | E 1.0e-5 eV/atom, F 0.01 eV/A, stress 0.05 GPa, disp 1.0e-3 A")
    sc_str = "x".join(str(s) for s in phonon_supercell)
    table = [
        ("Functional & pseudopotentials", "GGA-PBE, OTFG ultrasoft (norm-conserving if you use DFPT phonons)"),
        ("Plane-wave cut-off", f"{ecut} eV (fine FFT grid scale 2.0) - confirm with a cut-off convergence test"),
        ("k-point grid (Monkhorst-Pack)", f"{k_str}  (spacing ~0.03 1/A, 2pi-free)"),
        ("Spin", f"Spin-polarized, initial moments on {', '.join(magnetic)} - compare FM and AFM orderings"
         if spin else "Non-spin-polarized"),
        ("Electronic minimizer", ("Density mixing (Pulay), Gaussian smearing 0.05 eV - metallic system"
                                  if metallic else
                                  "Density mixing (Pulay), SCF tol 1e-7 eV/atom - insulator likely; "
                                  "use smearing if SCF does not converge")),
        ("Geometry optimization", geom),
        ("Phonons", f"Finite displacement, {sc_str} supercell (>=10 A, same as this screen), "
                    f"amplitude 0.01 A; or DFPT with norm-conserving potentials"),
        ("Elastic constants", "Elastic Constants task: 4 strain steps, max strain 0.003; check Born criteria"),
        ("Molecular dynamics check", f"NVT Nose-Hoover, {temperature:.0f} K, dt {md_dt} fs, 3-5 ps"
                                     + (" (separates H hopping from framework stability)" if has_h else "")),
    ]
    summary = (f"CASTEP: PBE/OTFG-USP | E_cut {ecut} eV | k {k_str} | "
               f"{'spin-polarized' if spin else 'non-magnetic'} | {'smearing' if metallic else 'insulator'}")

    lines = [f"! CASTEP .cell generated by Materials Screening Studio v3.0 - {atoms.get_chemical_formula()}",
             "%BLOCK LATTICE_CART", "ang"]
    for vec in np.asarray(atoms.cell.array):
        lines.append("  " + "  ".join(f"{x:16.10f}" for x in vec))
    lines += ["%ENDBLOCK LATTICE_CART", "", "%BLOCK POSITIONS_FRAC"]
    for sym, frac in zip(symbols, atoms.get_scaled_positions()):
        row = f"  {sym:<3s}" + "".join(f"{x:16.10f}" for x in frac)
        if spin and sym in MAGNETIC_SPIN:
            row += f"  SPIN={MAGNETIC_SPIN[sym]:.1f}"
        lines.append(row)
    lines += ["%ENDBLOCK POSITIONS_FRAC", "",
              f"KPOINTS_MP_GRID : {kgrid[0]} {kgrid[1]} {kgrid[2]}",
              "SYMMETRY_GENERATE", "SNAP_TO_SYMMETRY", ""]
    cell_text = "\n".join(lines)

    p = [f"! CASTEP .param generated by Materials Screening Studio v3.0",
         "task                 : GeometryOptimization",
         "xc_functional        : PBE",
         f"cut_off_energy       : {ecut} eV",
         "fine_grid_scale      : 2.0",
         "finite_basis_corr    : automatic",
         f"spin_polarized       : {'true' if spin else 'false'}",
         "elec_energy_tol      : 1.0e-7 eV",
         "max_scf_cycles       : 300",
         "mixing_scheme        : Pulay",
         "metals_method        : DM"]
    if metallic:
        p += ["smearing_scheme      : Gaussian", "smearing_width       : 0.05 eV"]
    else:
        p += ["! fix_occupancy     : true      ! enable for clear band-gap insulators"]
    if tight:
        p += ["geom_energy_tol      : 5.0e-6 eV", "geom_force_tol       : 0.005 eV/ang",
              "geom_stress_tol      : 0.02 GPa", "geom_disp_tol        : 5.0e-4 ang"]
    else:
        p += ["geom_energy_tol      : 1.0e-5 eV", "geom_force_tol       : 0.01 eV/ang",
              "geom_stress_tol      : 0.05 GPa", "geom_disp_tol        : 1.0e-3 ang"]
    p += ["geom_method          : BFGS", "geom_max_iter        : 300", "calculate_stress     : true",
          "write_checkpoint     : minimal", ""]
    return CastepAdvice(table=table, summary=summary, cell_text=cell_text, param_text="\n".join(p))


# =============================================================================
# 7) Result container & reporting
# =============================================================================
@dataclass
class ScreeningResult:
    params: JobParams
    model_label: str
    method: str
    source_file: str
    atoms_input: Atoms
    relax: RelaxResult
    sg_initial: Tuple[str, int, str]
    sg_relaxed: Tuple[str, int, str]
    phonon: PhononResult
    aimd: Optional[AIMDResult]
    elastic: Optional[ElasticResult]
    hull: Optional[HullResult]
    castep: CastepAdvice
    hydrogen: Optional[dict]
    started: float
    finished: float
    baseline: Optional["ScreeningResult"] = None
    notes: List[str] = field(default_factory=list)

    # -- verdicts -------------------------------------------------------------
    @property
    def phonon_stable(self) -> bool:
        return self.phonon.stable

    @property
    def aimd_ok(self) -> bool:
        return self.aimd is None or self.aimd.stable

    @property
    def mech_ok(self) -> bool:
        return self.elastic is None or self.elastic.born_stable

    @property
    def overall_stable(self) -> bool:
        return self.phonon_stable and self.aimd_ok and self.mech_ok

    def verdict(self) -> Tuple[str, str, str]:
        """(level, headline, advice) with level in pass/warn/fail."""
        if self.overall_stable:
            if self.hull and not self.hull.error and self.hull.e_above_hull is not None and self.hull.e_above_hull > 0.10:
                return ("warn", "Dynamically stable, but high E_hull",
                        "Lattice is stable, yet it lies >100 meV/atom above the MP hull - synthesis is unlikely.")
            return ("pass", "STABLE - ready for DFT verification",
                    "Export the CASTEP .cell/.param files or save the relaxed CIF for Materials Studio.")
        failed = []
        if not self.phonon_stable:
            failed.append("imaginary phonon modes")
        if not self.aimd_ok:
            failed.append("thermal (MD) instability")
        if not self.mech_ok:
            failed.append("Born elastic criteria violated")
        level = "fail" if not self.phonon_stable or not self.mech_ok else "warn"
        return (level, "UNSTABLE - " + ", ".join(failed),
                "Run Auto-Stabilize to follow the soft modes to a stable structure before DFT.")

    @property
    def formula(self) -> str:
        return self.relax.atoms.get_chemical_formula(mode="hill")

    @property
    def elapsed(self) -> float:
        return self.finished - self.started

    # -- report ---------------------------------------------------------------
    def report_lines(self) -> List[Tuple[str, str]]:
        """List of (text, tag) - tags: head, pass, warn, fail, info, normal, dim."""
        L: List[Tuple[str, str]] = []
        r = self.relax
        level, head, advice = self.verdict()
        L.append((f"VERDICT: {head}", level))
        L.append((advice, "dim"))
        L.append(("", "normal"))
        L.append(("STRUCTURE & RELAXATION", "head"))
        L.append((f"Formula {self.formula}  |  {len(r.atoms)} atoms  |  model {self.model_label} on {self.params.device.upper()}", "normal"))
        L.append((f"Method: {self.method}", "normal"))
        sym_state = "preserved" if self.sg_initial[1] == self.sg_relaxed[1] else "CHANGED"
        L.append((f"Space group {sg_label(self.sg_initial)} -> {sg_label(self.sg_relaxed)} ({sym_state})",
                  "pass" if sym_state == "preserved" else "warn"))
        a, b, c, al, be, ga = r.atoms.cell.cellpar()
        L.append((f"Lattice a={a:.4f} b={b:.4f} c={c:.4f} A | alpha={al:.2f} beta={be:.2f} gamma={ga:.2f} | "
                  f"V={r.atoms.get_volume():.3f} A^3 | rho={density_g_cm3(r.atoms):.3f} g/cm^3", "normal"))
        conv_tag = "pass" if r.converged else "warn"
        L.append((f"Energy {r.energy_per_atom:.5f} eV/atom | relaxation {'converged' if r.converged else 'NOT converged'} "
                  f"in {r.steps} steps (fmax {r.fmax_final:.4f} / target {r.fmax_target} eV/A, max stress {r.max_stress_gpa:.3f} GPa)"
                  + (" | FixSymmetry on" if r.symmetry_constrained else ""), conv_tag))
        if self.hydrogen:
            h = self.hydrogen
            L.append((f"Hydrogen capacity {h['gravimetric_wt_pct']:.2f} wt% | {h['volumetric_g_per_L']:.1f} g H2/L", "info"))
        L.append(("", "normal"))

        p = self.phonon
        L.append(("DYNAMIC STABILITY (PHONONS)", "head"))
        L.append((f"Min frequency {p.min_freq:.3f} THz at q=({p.min_q[0]:.3f}, {p.min_q[1]:.3f}, {p.min_q[2]:.3f}) "
                  f"-> {'[PASS] no imaginary modes' if p.stable else '[FAIL] imaginary modes present'}",
                  "pass" if p.stable else "fail"))
        L.append((f"Supercell {p.supercell[0]}x{p.supercell[1]}x{p.supercell[2]}, {p.n_displacements} displacements, "
                  f"q-mesh {p.mesh[0]}x{p.mesh[1]}x{p.mesh[2]}, max freq {p.max_freq:.2f} THz, "
                  f"Gamma acoustic min {p.gamma_acoustic_min:.3f} THz (excluded)", "dim"))
        if p.thermal:
            t = p.thermal
            L.append((f"Harmonic thermodynamics at {t['temperature_K']:.0f} K: F_vib={t['free_energy_kJ_mol']:.2f} kJ/mol, "
                      f"S={t['entropy_J_K_mol']:.2f} J/K/mol, Cv={t['heat_capacity_J_K_mol']:.2f} J/K/mol (per cell)", "dim"))
        L.append(("", "normal"))

        L.append(("THERMAL STABILITY (ML-MD)", "head"))
        if self.aimd is None:
            L.append(("Disabled", "dim"))
        else:
            m = self.aimd
            L.append((m.summary(), "pass" if m.stable else ("warn" if m.score >= 45 else "fail")))
            L.append(("RMSD by element: " + ", ".join(f"{k} {v:.2f} A" for k, v in m.rmsd_by_element.items())
                      + f" | <T> = {m.mean_temperature:.0f} K | supercell {'x'.join(map(str, m.supercell))}", "dim"))
            if m.h_mobile:
                L.append(("Hydrogen is mobile (diffusive) while the host framework stays intact - "
                          "relevant for H-storage / ionic conduction.", "info"))
        L.append(("", "normal"))

        L.append(("MECHANICAL STABILITY (ELASTIC TENSOR)", "head"))
        if self.elastic is None:
            L.append(("Disabled", "dim"))
        else:
            e = self.elastic
            L.append((e.summary(), "pass" if e.born_stable else "fail"))
            L.append((f"C11={e.C[0, 0]:.1f} C22={e.C[1, 1]:.1f} C33={e.C[2, 2]:.1f} C12={e.C[0, 1]:.1f} "
                      f"C13={e.C[0, 2]:.1f} C23={e.C[1, 2]:.1f} C44={e.C[3, 3]:.1f} C55={e.C[4, 4]:.1f} "
                      f"C66={e.C[5, 5]:.1f} GPa | min eigenvalue {np.min(e.eigenvalues):.1f} GPa | "
                      f"{'relaxed-ion' if e.relaxed_ions else 'clamped-ion'}", "dim"))
        L.append(("", "normal"))

        L.append(("THERMODYNAMIC STABILITY (MATERIALS PROJECT HULL)", "head"))
        if self.hull is None:
            L.append(("Disabled", "dim"))
        elif self.hull.error:
            L.append((f"Not available: {self.hull.error}", "warn"))
        else:
            hl = self.hull
            tag = "pass" if hl.e_above_hull <= 0.05 else ("warn" if hl.e_above_hull <= 0.10 else "fail")
            L.append((hl.summary(), tag))
            L.append((f"Known MP polymorphs: {hl.known_polymorphs} | {hl.n_entries} entries | {hl.method}", "dim"))
            if hl.warning:
                L.append((hl.warning, "warn"))
        L.append(("", "normal"))

        if self.baseline is not None:
            b = self.baseline
            L.append(("AUTO-STABILIZATION: BEFORE -> AFTER", "head"))
            L.append((f"Min phonon freq {b.phonon.min_freq:.3f} -> {self.phonon.min_freq:.3f} THz", "info"))
            if b.aimd is not None and self.aimd is not None:
                L.append((f"ML-MD score {b.aimd.score:.0f}% -> {self.aimd.score:.0f}%", "info"))
            dE = 1000.0 * (self.relax.energy_per_atom - b.relax.energy_per_atom)
            L.append((f"Energy change {dE:+.1f} meV/atom | cell {len(b.relax.atoms)} -> {len(self.relax.atoms)} atoms", "info"))
            for note in self.notes:
                L.append(("  - " + note, "dim"))
            L.append(("", "normal"))

        L.append(("CASTEP SETTINGS ADVISOR", "head"))
        L.append((self.castep.summary, "info"))
        L.append((f"Completed in {self.elapsed / 60.0:.1f} min", "dim"))
        return L

    def report_text(self) -> str:
        return "\n".join(text for text, _ in self.report_lines())

    def summary_dict(self) -> dict:
        r = self.relax
        d = {
            "software": "Materials Screening Studio 3.0.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.finished)),
            "source_file": os.path.basename(self.source_file) if self.source_file else "",
            "formula": self.formula,
            "n_atoms": len(r.atoms),
            "model": self.model_label,
            "device": self.params.device,
            "method": self.method,
            "verdict": self.verdict()[1],
            "space_group_initial": sg_label(self.sg_initial),
            "space_group_relaxed": sg_label(self.sg_relaxed),
            "relaxation": {"energy_eV_per_atom": r.energy_per_atom, "converged": r.converged, "steps": r.steps,
                           "fmax_final_eV_A": r.fmax_final, "fmax_target_eV_A": r.fmax_target,
                           "max_stress_GPa": r.max_stress_gpa, "fix_symmetry": r.symmetry_constrained},
            "lattice": dict(zip(["a", "b", "c", "alpha", "beta", "gamma"], [float(x) for x in r.atoms.cell.cellpar()])),
            "volume_A3": float(r.atoms.get_volume()),
            "density_g_cm3": density_g_cm3(r.atoms),
            "hydrogen_capacity": self.hydrogen,
            "phonons": {"stable": self.phonon.stable, "min_freq_THz": self.phonon.min_freq,
                        "min_q": self.phonon.min_q, "supercell": self.phonon.supercell, "mesh": self.phonon.mesh,
                        "n_displacements": self.phonon.n_displacements, "tolerance_THz": self.phonon.tolerance,
                        "thermal": self.phonon.thermal},
            "castep": dict(self.castep.table),
            "elapsed_s": self.elapsed,
        }
        if self.aimd is not None:
            m = self.aimd
            d["ml_md"] = {"stable": m.stable, "score_pct": m.score, "level": m.level, "temperature_K": m.temperature,
                          "steps": m.steps, "timestep_fs": m.timestep_fs, "supercell": m.supercell,
                          "max_host_disp_A": m.max_host_disp, "max_H_disp_A": m.max_h_disp,
                          "min_bond_ratio": m.min_bond_ratio, "energy_drift_eV_atom": m.energy_drift,
                          "rmsd_by_element_A": m.rmsd_by_element, "H_mobile": m.h_mobile}
        if self.elastic is not None:
            e = self.elastic
            d["elastic"] = {"born_stable": e.born_stable, "C_GPa": np.round(e.C, 3).tolist(),
                            "eigenvalues_GPa": np.round(e.eigenvalues, 3).tolist(), "B_Hill_GPa": e.K_H,
                            "G_Hill_GPa": e.G_H, "E_GPa": e.E, "poisson": e.nu, "pugh_B_over_G": e.pugh,
                            "universal_anisotropy": e.A_U, "relaxed_ions": e.relaxed_ions}
        if self.hull is not None:
            h = self.hull
            d["convex_hull"] = {"e_above_hull_eV_atom": h.e_above_hull, "formation_energy_eV_atom": h.formation_energy,
                                "decomposition": h.decomposition, "status": h.status, "method": h.method,
                                "known_polymorphs": h.known_polymorphs, "warning": h.warning, "error": h.error}
        if self.baseline is not None:
            d["stabilization"] = {"baseline_min_freq_THz": self.baseline.phonon.min_freq,
                                  "baseline_energy_eV_atom": self.baseline.relax.energy_per_atom,
                                  "notes": list(self.notes)}
        return d

    def methods_paragraph(self) -> str:
        p = self.params
        r = self.relax
        parts = [
            f"Structures were relaxed with the universal machine-learning interatomic potential {self.model_label} "
            f"[1] through the Atomic Simulation Environment (ASE) [2], optimising ionic positions and lattice vectors "
            f"(FrechetCellFilter; FIRE followed by BFGS) to a residual force below {r.fmax_target} eV/A"
            + (" while constraining the space-group symmetry" if r.symmetry_constrained else "") + ".",
            f"Harmonic phonons were obtained with phonopy [3] by finite displacements (0.01 A) in a "
            f"{'x'.join(map(str, self.phonon.supercell))} supercell and sampled on a Gamma-centred "
            f"{'x'.join(map(str, self.phonon.mesh))} q-mesh; a structure was considered dynamically stable when no "
            f"frequency (excluding the three acoustic modes at Gamma) was below {self.phonon.tolerance} THz.",
        ]
        if self.aimd is not None:
            m = self.aimd
            parts.append(f"Thermal stability was screened by Langevin NVT molecular dynamics with the same potential at "
                         f"{m.temperature:.0f} K for {m.sim_ps:.2f} ps (time step {m.timestep_fs} fs) in a "
                         f"{'x'.join(map(str, m.supercell))} supercell ({m.n_atoms} atoms).")
        if self.elastic is not None:
            parts.append("The full elastic tensor was computed from +-0.5% strains"
                         + (" with relaxed ions" if self.elastic.relaxed_ions else "")
                         + "; mechanical stability was assessed with the Born criteria (positive-definite C_ij) [4] "
                           "and polycrystalline moduli with the Voigt-Reuss-Hill average.")
        if self.hull is not None and not self.hull.error:
            parts.append("The energy above the convex hull was evaluated against Materials Project [5] GGA/GGA+U "
                         "entries using pymatgen [6], with MP2020 energy corrections applied to the ML energy.")
        refs = ("References: [1] I. Batatia et al., arXiv:2401.00096 (MACE foundation models) / B. Deng et al., "
                "Nat. Mach. Intell. 5, 1031 (2023) (CHGNet); [2] A. H. Larsen et al., J. Phys.: Condens. Matter 29, "
                "273002 (2017); [3] A. Togo, J. Phys. Soc. Jpn. 92, 012001 (2023); [4] F. Mouhat and F.-X. Coudert, "
                "Phys. Rev. B 90, 224104 (2014); [5] A. Jain et al., APL Mater. 1, 011002 (2013); [6] S. P. Ong et al., "
                "Comput. Mater. Sci. 68, 314 (2013).")
        return " ".join(parts) + "\n\n" + refs

    def report_markdown(self) -> str:
        level, head, advice = self.verdict()
        md = [f"# Screening report - {self.formula}", "",
              f"**Verdict:** {head}  ", f"{advice}", ""]
        current = None
        for text, tag in self.report_lines()[3:]:
            if tag == "head":
                md += ["", f"## {text.title()}", ""]
                current = text
            elif text:
                md.append(f"- {text}")
        md += ["", "## Methods", "", self.methods_paragraph(), ""]
        return "\n".join(md)


# =============================================================================
# 8) Orchestration
# =============================================================================
def _evaluate_candidate(atoms, calc, params: JobParams, cancel, span: _Span, label: str,
                        keep_symmetry: bool, fmax: float):
    relax = relax_structure(atoms, calc, fmax=fmax, max_steps=params.max_relax_steps,
                            keep_symmetry=keep_symmetry, cancel=cancel, progress=span.sub(0.0, 0.35),
                            label=f"{label} relax")
    phon = run_phonons(relax.atoms, calc, tolerance=params.phonon_tol_thz, cancel=cancel,
                       progress=span.sub(0.35, 0.75), label=f"{label} phonons",
                       temperature=params.aimd_temp_k)
    aimd = None
    if params.do_aimd:
        aimd = run_aimd(relax.atoms, calc, params.aimd_temp_k, params.aimd_steps, cancel=cancel,
                        progress=span.sub(0.75, 1.0), label=f"{label} ML-MD")
    return relax, phon, aimd


def _rank(phon: PhononResult, aimd: Optional[AIMDResult], energy_per_atom: float):
    passes = int(phon.stable) + int(aimd is None or aimd.stable)
    return (passes, round(min(phon.min_freq, 0.0), 3), round(aimd.score if aimd else 0.0, 1), -energy_per_atom)


def _finish(params, calc, model_label, method, source_file, atoms_input, relax, phon, aimd,
            sg_init, cancel, span: _Span, log: LogFn, started, baseline=None, notes=None,
            reuse_elastic=None, reuse_hull=None):
    elastic = reuse_elastic
    if params.do_elastic and elastic is None:
        try:
            elastic = elastic_tensor(relax.atoms, calc, fmax=params.fmax, cancel=cancel,
                                     progress=span.sub(0.0, 0.6), label="Elastic tensor")
        except JobCancelled:
            raise
        except Exception as exc:
            log("warn", f"Elastic tensor skipped: {exc}")
            elastic = None
    hull = reuse_hull
    if params.do_hull and hull is None:
        hull = compute_hull(relax.atoms, relax.energy, params.api_key,
                            MODEL_CATALOG.get(params.model_key, MODEL_CATALOG[DEFAULT_MODEL]),
                            cancel=cancel, progress=span.sub(0.6, 0.95))
        if hull.error:
            log("warn", f"E_hull: {hull.error}")
    castep = castep_advice(relax.atoms, phon.stable, aimd is None or aimd.stable,
                           params.aimd_temp_k, phon.supercell)
    span(1.0, "Finalizing report")
    return ScreeningResult(
        params=params, model_label=model_label, method=method, source_file=source_file,
        atoms_input=atoms_input, relax=relax, sg_initial=sg_init, sg_relaxed=spacegroup_info(relax.atoms),
        phonon=phon, aimd=aimd, elastic=elastic, hull=hull, castep=castep,
        hydrogen=hydrogen_capacity(relax.atoms), started=started, finished=time.time(),
        baseline=baseline, notes=list(notes or []),
    )


def run_screening(params: JobParams, atoms: Atoms, source_file: str = "", cancel=None,
                  progress: Optional[ProgressFn] = None, log: LogFn = _noop_log) -> ScreeningResult:
    started = time.time()
    span = _Span(progress)
    span(0.0, f"Loading {params.model_key} on {params.device.upper()} (first use downloads the model)")
    calc, model_label = load_calculator(params.model_key, params.device, log)
    log("info", f"Model ready: {model_label} on {params.device.upper()}")
    check_cancel(cancel)

    sg_init = spacegroup_info(atoms)
    relax = relax_structure(atoms, calc, fmax=params.fmax, max_steps=params.max_relax_steps,
                            keep_symmetry=params.keep_symmetry, cancel=cancel,
                            progress=span.sub(0.03, 0.22), label="Relaxation")
    log("info" if relax.converged else "warn",
        f"Relaxation {'converged' if relax.converged else 'did NOT converge'}: {relax.steps} steps, "
        f"fmax {relax.fmax_final:.4f} eV/A, E = {relax.energy_per_atom:.5f} eV/atom")

    phon = run_phonons(relax.atoms, calc, tolerance=params.phonon_tol_thz, cancel=cancel,
                       progress=span.sub(0.22, 0.55), label="Phonons", temperature=params.aimd_temp_k)
    log("pass" if phon.stable else "fail",
        f"Phonons: min frequency {phon.min_freq:.3f} THz ({'stable' if phon.stable else 'imaginary modes'})")

    aimd = None
    if params.do_aimd:
        aimd = run_aimd(relax.atoms, calc, params.aimd_temp_k, params.aimd_steps, cancel=cancel,
                        progress=span.sub(0.55, 0.82), label="ML-MD")
        log("pass" if aimd.stable else "warn", "ML-MD: " + aimd.summary())

    result = _finish(params, calc, model_label, "ML relaxation + stability screening", source_file, atoms,
                     relax, phon, aimd, sg_init, cancel, span.sub(0.82, 1.0), log, started)
    if result.elastic is not None:
        log("pass" if result.elastic.born_stable else "fail", result.elastic.summary())
    if result.hull is not None and not result.hull.error:
        log("info", result.hull.summary())
    return result


def run_stabilization(params: JobParams, baseline: ScreeningResult, cancel=None,
                      progress: Optional[ProgressFn] = None, log: LogFn = _noop_log,
                      max_cell_atoms: int = 128) -> ScreeningResult:
    started = time.time()
    span = _Span(progress)
    span(0.0, f"Loading {params.model_key}")
    calc, model_label = load_calculator(params.model_key, params.device, log)
    notes: List[str] = []
    tight_fmax = max(0.002, min(params.fmax, 0.005))

    base_relax, base_phon, base_aimd = baseline.relax, baseline.phonon, baseline.aimd
    if params.do_aimd and base_aimd is None:
        base_aimd = run_aimd(base_relax.atoms, calc, params.aimd_temp_k, params.aimd_steps, cancel=cancel,
                             progress=span.sub(0.0, 0.1), label="Baseline ML-MD")
    best = {"method": "Input structure (no change)", "relax": base_relax, "phon": base_phon, "aimd": base_aimd}
    best_rank = _rank(base_phon, base_aimd, base_relax.energy_per_atom)
    amplitudes = [0.10, 0.18, 0.28]
    n_slots = len(amplitudes) + 1

    for rnd, amp in enumerate(amplitudes, 1):
        check_cancel(cancel)
        if best["phon"].stable and (best["aimd"] is None or best["aimd"].stable):
            break
        slot = span.sub(0.1 + 0.85 * (rnd - 1) / n_slots, 0.1 + 0.85 * rnd / n_slots)
        cur_atoms = best["relax"].atoms
        mode = softest_mode(best["phon"], len(cur_atoms))
        if mode is None or mode[0] > params.phonon_tol_thz:
            if not best["phon"].stable:
                notes.append(f"Round {rnd}: the soft mode is incommensurate with small supercells - stopped.")
            break
        freq, q, evec = mode
        mult = commensurate_multiples(q)
        if len(cur_atoms) * int(np.prod(mult)) > max_cell_atoms:
            notes.append(f"Round {rnd}: required {'x'.join(map(str, mult))} supercell exceeds "
                         f"{max_cell_atoms} atoms - stopped.")
            break
        q_txt = "(" + ", ".join(f"{x:.2f}" for x in q) + ")"
        log("info", f"Round {rnd}: soft mode {freq:.3f} THz at q={q_txt}, {'x'.join(map(str, mult))} cell, amplitude {amp} A")

        trials = []
        for t_idx, sign in enumerate((1, -1)):
            check_cancel(cancel)
            cand = displace_along_mode(cur_atoms, q, evec, amp, sign)
            rel = relax_structure(cand, calc, fmax=tight_fmax, max_steps=params.max_relax_steps,
                                  keep_symmetry=False, cancel=cancel,
                                  progress=slot.sub(0.15 * t_idx, 0.15 * (t_idx + 1)),
                                  label=f"Round {rnd} {'+' if sign > 0 else '-'}mode relax")
            trials.append(rel)
        rel = min(trials, key=lambda rr: rr.energy_per_atom)
        phon = run_phonons(rel.atoms, calc, tolerance=params.phonon_tol_thz, cancel=cancel,
                           progress=slot.sub(0.3, 0.7), label=f"Round {rnd} phonons",
                           temperature=params.aimd_temp_k)
        aimd = None
        if params.do_aimd:
            aimd = run_aimd(rel.atoms, calc, params.aimd_temp_k, params.aimd_steps, cancel=cancel,
                            progress=slot.sub(0.7, 1.0), label=f"Round {rnd} ML-MD")
        rank = _rank(phon, aimd, rel.energy_per_atom)
        dE = 1000.0 * (rel.energy_per_atom - best["relax"].energy_per_atom)
        msg = (f"Round {rnd} (q={q_txt}, amp {amp} A): min freq {phon.min_freq:.3f} THz, "
               f"dE {dE:+.1f} meV/atom" + (f", MD score {aimd.score:.0f}%" if aimd else ""))
        if rank > best_rank:
            best = {"method": f"Soft-mode following, round {rnd} (q={q_txt}, {'x'.join(map(str, mult))} cell)",
                    "relax": rel, "phon": phon, "aimd": aimd}
            best_rank = rank
            notes.append(msg + " -> accepted")
            log("pass", msg + " -> accepted")
        else:
            notes.append(msg + " -> rejected (not better)")
            log("warn", msg + " -> rejected (not better)")

    # MD anneal & quench when the thermal check still fails
    if params.do_aimd and best["aimd"] is not None and not best["aimd"].stable:
        check_cancel(cancel)
        snap = best["aimd"].final_atoms
        if snap is not None and len(snap) <= 200:  # run_aimd never builds MD cells above 200 atoms
            slot = span.sub(0.1 + 0.85 * (n_slots - 1) / n_slots, 0.95)
            log("info", f"Anneal & quench: relaxing the {len(snap)}-atom MD snapshot")
            rel = relax_structure(snap, calc, fmax=tight_fmax, max_steps=params.max_relax_steps,
                                  keep_symmetry=False, cancel=cancel, progress=slot.sub(0.0, 0.3),
                                  label="Anneal-quench relax")
            phon = run_phonons(rel.atoms, calc, tolerance=params.phonon_tol_thz, cancel=cancel,
                               progress=slot.sub(0.3, 0.7), label="Anneal-quench phonons",
                               temperature=params.aimd_temp_k)
            aimd = run_aimd(rel.atoms, calc, params.aimd_temp_k, params.aimd_steps, cancel=cancel,
                            progress=slot.sub(0.7, 1.0), label="Anneal-quench ML-MD")
            rank = _rank(phon, aimd, rel.energy_per_atom)
            msg = (f"Anneal & quench: min freq {phon.min_freq:.3f} THz, MD score {aimd.score:.0f}%, "
                   f"dE {1000 * (rel.energy_per_atom - best['relax'].energy_per_atom):+.1f} meV/atom")
            if rank > best_rank:
                best = {"method": "MD anneal & quench", "relax": rel, "phon": phon, "aimd": aimd}
                best_rank = rank
                notes.append(msg + " -> accepted")
                log("pass", msg + " -> accepted")
            else:
                notes.append(msg + " -> rejected")
                log("warn", msg + " -> rejected")
        else:
            notes.append("Anneal & quench skipped (no MD snapshot or MD cell larger than 200 atoms).")

    unchanged = best["relax"] is base_relax
    if unchanged:
        notes.append("No candidate improved on the input structure; the input is kept (never replaced by a worse one).")
        log("warn", "Auto-stabilization found no better structure - keeping the input structure.")
    return _finish(
        params, calc, model_label, best["method"], baseline.source_file, baseline.atoms_input,
        best["relax"], best["phon"], best["aimd"], baseline.sg_initial, cancel, span.sub(0.95, 1.0), log,
        started, baseline=baseline, notes=notes,
        reuse_elastic=baseline.elastic if unchanged else None,
        reuse_hull=baseline.hull if unchanged else None,
    )


# =============================================================================
# Workflow description (used by the flowchart export)
# =============================================================================
def flowchart_nodes():
    return [
        ("1. Structure", "CIF / POSCAR, disorder\ncheck, space group"),
        ("2. ML relaxation", "FIRE -> BFGS cell+ions\nFixSymmetry, real fmax"),
        ("3. Phonons", "phonopy, >=10 A cell\nGamma-acoustic excluded"),
        ("4. ML-MD", "Langevin NVT, >=8 A cell\ndrift, bonds, H mobility"),
        ("5. Elastic & hull", "6x6 C_ij, Born, VRH\nMP2020-corrected E_hull"),
        ("6. CASTEP export", ".cell + .param\nmethods & report"),
    ]
