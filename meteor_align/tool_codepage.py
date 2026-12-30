"""Let the bundled Hugin and Enblend programs open folder and file names in any language.

They read paths through the Windows ANSI code page, which holds only a few scripts. An
activeCodePage=UTF-8 entry in each program's manifest (Windows 10 1903 and later; older
Windows ignores it) makes that code page UTF-8. Only copies are changed: the installer's
payload, and for a source checkout the folder written by running this file.

Standard library only: freeze.py loads this file by path.
"""
import ctypes
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path
import shutil
import sys
import tempfile
from time import sleep

_ENTRY = b'>UTF-8</activeCodePage>'
_SETTING = (b'<application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>'
            b'<activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings"'
            + _ENTRY + b'</windowsSettings></application>')
_MANIFEST, _ID = 24, 1  # RT_MANIFEST, CREATEPROCESS_MANIFEST_RESOURCE_ID
DEPENDENCIES = Path(__file__).resolve().parents[1] / '.local/project-dependencies'
UPSTREAM, PATCHED = DEPENDENCIES / 'hugin-2026/Hugin/bin', DEPENDENCIES / 'hugin-2026-utf8/Hugin/bin'


@lru_cache(maxsize=None)
def _patched(path, mtime_ns):
    return _ENTRY in Path(path).read_bytes()


def tool_encoding(exe):
    """The encoding in which this program reads file names, including those inside a .pto."""
    if sys.platform != 'win32':
        return 'utf-8'
    exe = Path(exe)
    if sys.getwindowsversion().build >= 18362 and _patched(str(exe), exe.stat().st_mtime_ns):
        return 'utf-8'
    return 'mbcs'


def _kernel():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    languages = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p,
                                   wintypes.WORD, wintypes.LPARAM)
    for name, result, arguments in (
            ('LoadLibraryExW', wintypes.HMODULE, (wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)),
            ('FindResourceW', wintypes.HRSRC, (wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p)),
            ('LoadResource', wintypes.HGLOBAL, (wintypes.HMODULE, wintypes.HRSRC)),
            ('LockResource', ctypes.c_void_p, (wintypes.HGLOBAL,)),
            ('SizeofResource', wintypes.DWORD, (wintypes.HMODULE, wintypes.HRSRC)),
            ('EnumResourceLanguagesW', wintypes.BOOL,
             (wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p, languages, wintypes.LPARAM)),
            ('FreeLibrary', wintypes.BOOL, (wintypes.HMODULE,)),
            ('BeginUpdateResourceW', wintypes.HANDLE, (wintypes.LPCWSTR, wintypes.BOOL)),
            ('UpdateResourceW', wintypes.BOOL, (wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                                wintypes.WORD, ctypes.c_void_p, wintypes.DWORD)),
            ('EndUpdateResourceW', wintypes.BOOL, (wintypes.HANDLE, wintypes.BOOL))):
        function = getattr(kernel, name)
        function.restype, function.argtypes = result, arguments
    return kernel, languages


def add_utf8(exe):
    """Add the UTF-8 code page to one program's embedded manifest; a no-op when it is there."""
    exe = Path(exe)
    if _ENTRY in exe.read_bytes():
        return
    kernel, callback = _kernel()

    def check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return ok

    module = check(kernel.LoadLibraryExW(str(exe), None, 2))  # LOAD_LIBRARY_AS_DATAFILE
    try:
        resource = check(kernel.FindResourceW(module, _ID, _MANIFEST))
        manifest = ctypes.string_at(check(kernel.LockResource(check(kernel.LoadResource(module, resource)))),
                                    kernel.SizeofResource(module, resource))
        languages = []
        collect = callback(lambda *found: languages.append(found[3]) or True)
        check(kernel.EnumResourceLanguagesW(module, _MANIFEST, _ID, collect, 0))
    finally:
        kernel.FreeLibrary(module)
    if b'</assembly>' not in manifest or b'activeCodePage' in manifest:
        raise ValueError(f'Unexpected manifest in {exe.name}')
    manifest = manifest.replace(b'</assembly>', _SETTING + b'</assembly>')
    update = check(kernel.BeginUpdateResourceW(str(exe), False))
    written = kernel.UpdateResourceW(update, _MANIFEST, _ID, languages[0], manifest, len(manifest))
    check(kernel.EndUpdateResourceW(update, not written) and written)


def prepare(source=UPSTREAM, target=PATCHED):
    """A patched copy of `source` for a source checkout; the originals stay as downloaded."""
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='partial-', dir=target.parent))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        for exe in staging.glob('*.exe'):
            add_utf8(exe)
        for attempt in range(100):  # a virus scanner holds the new programs open for a moment
            try:
                staging.rename(target)
                break
            except OSError:
                if target.is_dir():
                    break  # another process finished first
                if attempt == 99:
                    raise
                sleep(.1)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


if __name__ == '__main__':
    print(prepare())
