"""
studio_config.py - persistent settings and secure API-key storage.

The Materials Project API key is entered once and remembered on the user's PC:
  * Windows: encrypted with DPAPI (CryptProtectData) - only the same Windows
    user account on the same machine can decrypt it.
  * Other OS: stored base64-encoded in the user's private config folder.

Settings live in  %APPDATA%\\MaterialsScreeningStudio\\settings.json
"""

import base64
import json
import os
import sys
import threading

APP_NAME = "MaterialsScreeningStudio"
APP_TITLE = "Materials Screening Studio"
APP_VERSION = "3.0.0"
APP_TAGLINE = "ML-accelerated DFT pre-screening & auto-stabilization"

DEFAULTS = {
    "model": "MACE-MPA-0",
    "keep_symmetry": True,
    "do_aimd": True,
    "do_elastic": True,
    "do_hull": True,
    "aimd_temp_k": "300",
    "aimd_steps": "1000",
    "fmax": "0.01",
    "max_relax_steps": 600,
    "phonon_tol_thz": -0.05,
    "plot_format": "PNG",
    "plot_dpi": "600",
    "snap_format": "PNG",
    "snap_dpi": "600",
    "flow_format": "PNG",
    "flow_dpi": "600",
    "last_dir": "",
    "first_run_prompt_done": False,
    "window_geometry": "",
}


def app_data_dir():
    """Per-user writable folder for settings and logs."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, APP_NAME)
    os.makedirs(path, exist_ok=True)
    return path


def logs_dir():
    path = os.path.join(app_data_dir(), "logs")
    os.makedirs(path, exist_ok=True)
    return path


def resource_path(*parts):
    """Locate a bundled resource both in source checkouts and PyInstaller builds."""
    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)))
        candidates.append(os.path.dirname(sys.executable))
    candidates.append(os.path.dirname(os.path.abspath(__file__)))
    for base in candidates:
        path = os.path.join(base, *parts)
        if os.path.exists(path):
            return path
    return os.path.join(candidates[-1], *parts)


def mask_key(key):
    key = (key or "").strip()
    if not key:
        return "not set"
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}••••••{key[-4:]}"


# ---------------------------------------------------------------------------
# Windows DPAPI helpers (no third-party dependency)
# ---------------------------------------------------------------------------
_DPAPI_PREFIX = "dpapi:"
_B64_PREFIX = "b64:"


def _dpapi_available():
    return os.name == "nt"


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    _CRYPTPROTECT_UI_FORBIDDEN = 0x01

    def _blob_from_bytes(data):
        buf = ctypes.create_string_buffer(data, len(data))
        blob = _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        return blob, buf  # keep buf alive while blob is used

    def _dpapi_call(func, data):
        blob_in, _keepalive = _blob_from_bytes(data)
        blob_out = _DataBlob()
        ok = func(
            ctypes.byref(blob_in), None, None, None, None,
            _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(blob_out),
        )
        if not ok:
            raise ctypes.WinError()
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(ctypes.cast(blob_out.pbData, ctypes.c_void_p))

    def _protect(data):
        return _dpapi_call(ctypes.windll.crypt32.CryptProtectData, data)

    def _unprotect(data):
        return _dpapi_call(ctypes.windll.crypt32.CryptUnprotectData, data)
else:  # pragma: no cover - non-Windows
    def _protect(data):
        raise OSError("DPAPI not available")

    def _unprotect(data):
        raise OSError("DPAPI not available")


def encrypt_secret(text):
    raw = text.encode("utf-8")
    if _dpapi_available():
        try:
            return _DPAPI_PREFIX + base64.b64encode(_protect(raw)).decode("ascii")
        except Exception:
            pass
    return _B64_PREFIX + base64.b64encode(raw).decode("ascii")


def decrypt_secret(token):
    if not token:
        return ""
    try:
        if token.startswith(_DPAPI_PREFIX):
            return _unprotect(base64.b64decode(token[len(_DPAPI_PREFIX):])).decode("utf-8")
        if token.startswith(_B64_PREFIX):
            return base64.b64decode(token[len(_B64_PREFIX):]).decode("utf-8")
    except Exception:
        return ""
    return ""


# ---------------------------------------------------------------------------
# Settings store
# ---------------------------------------------------------------------------
class Settings:
    """Small JSON-backed settings store with atomic writes."""

    def __init__(self, filename="settings.json"):
        self.path = os.path.join(app_data_dir(), filename)
        self._lock = threading.Lock()
        self.data = dict(DEFAULTS)
        self._secret_token = ""
        self.load()

    def load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(stored, dict):
            return
        for key, value in stored.items():
            if key == "mp_api_key_secure":
                self._secret_token = value if isinstance(value, str) else ""
            elif key in DEFAULTS:
                self.data[key] = value

    def save(self):
        with self._lock:
            payload = dict(self.data)
            if self._secret_token:
                payload["mp_api_key_secure"] = self._secret_token
            tmp = self.path + ".tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2)
                os.replace(tmp, self.path)
            except OSError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def get(self, key, default=None):
        return self.data.get(key, DEFAULTS.get(key, default))

    def set(self, key, value, save=True):
        self.data[key] = value
        if save:
            self.save()

    # -- API key ------------------------------------------------------------
    def get_api_key(self):
        """Return (key, source) where source is 'saved', 'environment' or 'none'."""
        saved = decrypt_secret(self._secret_token)
        if saved:
            return saved, "saved"
        for env_name in ("MP_API_KEY", "PMG_MAPI_KEY"):
            env_val = os.environ.get(env_name, "").strip()
            if env_val:
                return env_val, "environment"
        return "", "none"

    def set_api_key(self, key):
        key = (key or "").strip()
        self._secret_token = encrypt_secret(key) if key else ""
        self.save()

    def clear_api_key(self):
        self._secret_token = ""
        self.save()

    def api_key_storage_label(self):
        if self._secret_token.startswith(_DPAPI_PREFIX):
            return "Encrypted with Windows DPAPI (this Windows user only)"
        if self._secret_token.startswith(_B64_PREFIX):
            return "Stored in your private settings folder"
        return "Not stored"
