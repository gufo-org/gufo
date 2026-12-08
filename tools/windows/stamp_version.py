#!/usr/bin/env python3
"""Give DLLs that Gufo builds a version resource (publisher, product, version).

IRON links the NPU dispatch libraries without one, and antivirus heuristics
treat an anonymous unsigned DLL as suspect. Run on the packaged files, so a
cached build of a design carries the version of the release that ships it.
Windows only: the resource goes in through UpdateResourceW.
"""

import argparse
import ctypes
import re
import struct
from ctypes import wintypes
from pathlib import Path

COMPANY = "gufo contributors"
PRODUCT = "Gufo"
COPYRIGHT = "Copyright (c) 2026 gufo contributors. MIT License."

RT_VERSION = 16
LANGUAGE = 0x0409  # en-US
CODE_PAGE = 1200  # UTF-16


def _node(key, value=b"", *, text=False, children=()):
    """One VS_VERSIONINFO block: header, key, value and children, each
    starting 4-byte aligned. A text value counts its length in UTF-16 units."""
    def pad(data):
        return data + b"\0" * (-len(data) % 4)

    key_bytes = (key + "\0").encode("utf-16-le")
    body = pad(struct.pack("<HHH", 0, 0, 0) + key_bytes) + value
    for child in children:
        body = pad(body) + child
    value_length = len(value) // 2 if text else len(value)
    return struct.pack("<HHH", len(body), value_length, 1 if text else 0) + body[6:]


def version_resource(version, description, file_name):
    """VS_VERSIONINFO for `version` ("X.Y.Z") of the file `file_name`."""
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        raise ValueError(f"version must be X.Y.Z, not {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    if max(major, minor, patch) > 0xFFFF:
        raise ValueError(f"version {version} does not fit a file version")
    ms, ls = major << 16 | minor, patch << 16
    fixed = struct.pack(
        "<13I",
        0xFEEF04BD, 0x00010000,  # signature, structure version
        ms, ls, ms, ls,  # file and product version
        0x3F, 0,  # flags mask, flags
        0x00040004,  # VOS_NT_WINDOWS32
        2, 0,  # VFT_DLL
        0, 0)  # date
    strings = {
        "CompanyName": COMPANY,
        "FileDescription": description,
        "FileVersion": version,
        "InternalName": Path(file_name).stem,
        "LegalCopyright": COPYRIGHT,
        "OriginalFilename": file_name,
        "ProductName": PRODUCT,
        "ProductVersion": version,
    }
    table = _node(f"{LANGUAGE:04x}{CODE_PAGE:04x}", text=True, children=[
        _node(name, (value + "\0").encode("utf-16-le"), text=True)
        for name, value in strings.items()
    ])
    translation = _node("Translation", struct.pack("<HH", LANGUAGE, CODE_PAGE))
    return _node("VS_VERSION_INFO", fixed, children=[
        _node("StringFileInfo", text=True, children=[table]),
        _node("VarFileInfo", text=True, children=[translation]),
    ])


def stamp(path, version, description):
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel32.BeginUpdateResourceW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    kernel32.UpdateResourceW.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.LPVOID, wintypes.WORD,
        wintypes.LPVOID, wintypes.DWORD]
    kernel32.EndUpdateResourceW.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    data = version_resource(version, description, path.name)
    handle = kernel32.BeginUpdateResourceW(str(path), False)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel32.UpdateResourceW(handle, RT_VERSION, 1, LANGUAGE, data, len(data)):
        error = ctypes.get_last_error()
        kernel32.EndUpdateResourceW(handle, True)
        raise ctypes.WinError(error)
    if not kernel32.EndUpdateResourceW(handle, False):
        raise ctypes.WinError(ctypes.get_last_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="X.Y.Z")
    parser.add_argument("--description", required=True,
                        help="FileDescription; the file's stem is appended")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        stamp(path, args.version, f"{args.description} ({path.stem})")


if __name__ == "__main__":
    main()
