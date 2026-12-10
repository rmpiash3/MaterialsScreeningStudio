"""PyInstaller runtime hook: make bundled native DLLs (spglib, phonopy, torch) loadable."""
import os
import sys


def _register_dll_dirs():
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.argv[0])))
    candidates = [base_dir]
    for sub in ("spglib", "spglib.libs", "phonopy", os.path.join("torch", "lib"), os.path.join("Library", "bin")):
        candidates.append(os.path.join(base_dir, sub))
    try:  # every delvewheel "<package>.libs" folder
        for name in os.listdir(base_dir):
            if name.endswith(".libs"):
                candidates.append(os.path.join(base_dir, name))
    except OSError:
        pass
    for root_dir, _dirs, files in os.walk(base_dir):
        if root_dir not in candidates and any(f.lower().endswith((".dll", ".pyd")) and
                                              ("spglib" in f.lower() or "symspg" in f.lower()) for f in files):
            candidates.append(root_dir)

    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for d in candidates:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            if d not in path_parts:
                path_parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(path_parts)


_register_dll_dirs()
