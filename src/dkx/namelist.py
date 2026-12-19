"""Minimal parser for SFINCS Fortran namelist files.

Goals:
- No third-party dependency (no f90nml).
- Parse the SFINCS v3 example `input.namelist` files in `sfincs/fortran/version3/examples`.

This is not a complete Fortran namelist implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

Number = Union[int, float]
Scalar = Union[str, bool, Number]
Value = Union[Scalar, List[Scalar]]


def _strip_fortran_comments(line: str) -> str:
    """Remove '!' comments, respecting quoted strings."""
    out: List[str] = []
    quote_char: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if ch in {"'", '"'}:
            if quote_char is None:
                quote_char = ch
            elif quote_char == ch:
                quote_char = None
            out.append(ch)
        elif ch == "!" and quote_char is None:
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out)


_GROUP_START_RE = re.compile(r"^\s*&\s*(?P<name>[A-Za-z_]\w*)\s*$", flags=re.IGNORECASE)
_GROUP_END_RE = re.compile(r"^\s*/\s*$")
_ASSIGN_RE = re.compile(r"(?P<key>[A-Za-z_]\w*(?:\([^\)]*\))?)\s*=", re.MULTILINE)


_TOKEN_RE = re.compile(r"""(?:[^\s,'"]|'[^']*'?|"[^"]*"?)+""")


def _tokenize_value_chunk(chunk: str) -> List[str]:
    """Split a value chunk on commas and whitespace, keeping quoted strings intact."""
    return _TOKEN_RE.findall(chunk)


_BOOL_TRUE = {"T", ".T.", ".TRUE.", "TRUE"}
_BOOL_FALSE = {"F", ".F.", ".FALSE.", "FALSE"}


def _parse_scalar(tok: str) -> Scalar:
    tok = tok.strip()
    # strings
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {"'", '"'}:
        return tok[1:-1]
    up = tok.upper()
    if up in _BOOL_TRUE:
        return True
    if up in _BOOL_FALSE:
        return False
    # integers
    if re.fullmatch(r"[+-]?\d+", tok):
        return int(tok)
    # floats (Fortran exponent forms)
    f = tok.replace("D", "E").replace("d", "E")
    try:
        return float(f)
    except ValueError:
        return tok


@dataclass(frozen=True)
class Namelist:
    groups: Dict[str, Dict[str, Value]]
    indexed: Dict[str, Dict[str, Dict[Tuple[int, ...], Scalar]]]
    source_path: Path | None = None
    source_text: str | None = None

    def group(self, name: str) -> Dict[str, Value]:
        """Scalar keys plus rank-1 indexed assignments (``Zs(1) = 2``) folded into vectors."""
        from .inputs import _merge_indexed  # noqa: PLC0415

        indexed = self.indexed.get(name.lower())
        group = self.groups.get(name.lower(), {})
        return _merge_indexed(dict(group), indexed) if indexed else group


def parse_sfincs_input_text(text: str, *, source_path: str | Path | None = None) -> Namelist:
    """Parse SFINCS namelist text into groups.

    This helper is useful for compact regression fixtures that embed small
    Fortran-v3 decks without keeping a directory of one-file inputs.
    """

    source = None if source_path is None else Path(source_path)
    lines = [_strip_fortran_comments(ln) for ln in text.splitlines()]

    groups: Dict[str, List[str]] = {}
    current_name: str | None = None
    current_lines: List[str] = []

    first_line: Dict[str, int] = {}
    for lineno, raw in enumerate(lines, 1):
        m = _GROUP_START_RE.match(raw)
        if m:
            if current_name is not None:
                raise ValueError(f"Nested namelist group found while in &{current_name}")
            current_name = m.group("name").lower()
            first_line[current_name] = lineno + 1
            current_lines = []
            continue
        if current_name is None:
            continue
        if _GROUP_END_RE.match(raw):
            groups[current_name] = current_lines
            current_name = None
            current_lines = []
            continue
        current_lines.append(raw)

    if current_name is not None:
        raise ValueError(f"Namelist &{current_name} not terminated by '/'")

    from .inputs import _apply_assignment  # noqa: PLC0415

    parsed_groups: Dict[str, Dict[str, Value]] = {}
    parsed_indexed: Dict[str, Dict[str, Dict[Tuple[int, ...], Scalar]]] = {}

    for gname, glines in groups.items():
        cleaned = "\n".join(glines)
        scalars: Dict[str, Value] = {}
        indexed: Dict[str, Dict[Tuple[int, ...], Scalar]] = {}

        matches = list(_ASSIGN_RE.finditer(cleaned))
        for i, m in enumerate(matches):
            val_end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
            chunk = cleaned[m.end() : val_end].strip()
            toks = _tokenize_value_chunk(re.sub(r",\s*$", "", chunk))
            line = first_line[gname] + cleaned.count("\n", 0, m.start())
            _apply_assignment(scalars, indexed, m.group("key"), [_parse_scalar(t) for t in toks], chunk, line)

        parsed_groups[gname] = scalars
        parsed_indexed[gname] = indexed

    nml = Namelist(groups=parsed_groups, indexed=parsed_indexed, source_path=source, source_text=text)
    # plan.md operating rule 11: a deck asking for a model dkx does not solve is
    # refused here, at deck-read time, rather than silently solved as the
    # adjacent model.  Deferred import keeps this parser a leaf module.
    from .inputs import check_supported_deck_options  # noqa: PLC0415

    check_supported_deck_options(nml)
    return nml


#: Leading bytes of the binary formats a user is most likely to hand this
#: function by mistake, mapped to what they actually are.
_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"CDF\x01", "a NetCDF classic file"),
    (b"CDF\x02", "a NetCDF 64-bit-offset file"),
    (b"\x89HDF\r\n\x1a\n", "an HDF5 file"),
    (b"\x93NUMPY", "a NumPy .npy file"),
    (b"PK\x03\x04", "a zip archive (.npz?)"),
)


def read_sfincs_input(path: str | Path) -> Namelist:
    """Parse a SFINCS `input.namelist` file into groups.

    Binary inputs are named rather than decoded.  A VMEC ``wout`` handed here --
    which is easy, since it is the other file a DKX user has in the directory --
    otherwise dies inside ``read_text`` with
    ``UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc8``, which says
    nothing about what was wrong or what to do about it.
    """
    source_path = Path(path).resolve()
    try:
        text = source_path.read_text()
    except UnicodeDecodeError as exc:
        head = source_path.open("rb").read(8)
        what = next((name for sig, name in _BINARY_SIGNATURES if head.startswith(sig)), None)
        if what is None:
            raise ValueError(
                f"{source_path} is not a text file, so it cannot be a SFINCS "
                f"input namelist ({exc})."
            ) from exc
        raise ValueError(
            f"{source_path} is {what}, not a SFINCS input namelist. "
            f"If it is a VMEC equilibrium, plot it directly with "
            f"`dkx {source_path.name}`, or point a namelist at it with "
            f"`equilibriumFile = \"{source_path.name}\"` and geometryScheme = 5."
        ) from exc
    return parse_sfincs_input_text(text, source_path=source_path)
