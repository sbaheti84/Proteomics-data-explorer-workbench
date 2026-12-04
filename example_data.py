"""
Example datasets: where they are, what each one is for, how to load them.

======================================================================
THE ONLY PART YOU NORMALLY EDIT IS THE REGISTRY BELOW.
======================================================================

If an example file is renamed, added or removed, change EXAMPLES and
nothing else. Every app reads this file, so one edit here fixes all of
them. Nothing outside this module knows a file name.

How the registry works
----------------------
EXAMPLES maps an app key to its slots. A slot is one place in that app
that takes a file, such as "the pGlyco table" or "the protein results".
Each slot lists the names it will accept, best first:

    "pglyco": ["pGlycoDB.csv", "pGlycoDB-GP-FDR-Pro-Quant-Site.csv"]

The first name that exists on disk wins. Listing several means one copy
of the workbench can carry trimmed demo files while another carries the
full exports, and both work without touching any app.

A name may also be a glob, which is the thing to reach for when a file
carries a run or date in its name:

    "pd": ["PD.csv", "*Quan_spectra*.csv"]

A slot may take several files at once, such as one run per sample.
Set "multi": true for it and every match is loaded:

    "runs": {"multi": True, "names": ["MSFragger_sample*.tsv"]}

Some apps accept the same data from more than one search engine, and a
set of example files only has to satisfy one of those ways in. "routes"
lists them, each as the slots that way needs:

    "routes": [["pglyco", "pd"], ["psm", "peptide"]]

The example counts as complete when any one route is complete. Without
"routes", every slot that is not marked optional is required.

Folders live under assets/example/<app key>/. The key is the folder
name, so a new app needs a folder and an entry here.
"""

from __future__ import annotations

import fnmatch
import io
import os
import sys
import zipfile
from pathlib import Path


# =====================================================================
# REGISTRY - edit this
# =====================================================================
EXAMPLES = {
    "GE": {
        "label": "GlycoExplorer (TMT)",
        # pGlyco with a Proteome Discoverer quant file, or MSFragger's two.
        "routes": [["pglyco", "pd"], ["psm", "peptide"]],
        "slots": {
            "pglyco": {
                "label": "pGlyco site table",
                "names": ["pGlycoDB.csv", "pGlycoDB-GP-FDR-Pro-Quant-Site.csv",
                          "pGlycoDB*.csv", "pGlycoDB*.txt"],
            },
            "pd": {
                "label": "Proteome Discoverer quant",
                "names": ["PD.csv", "*Quan_spectra*.csv", "*PSMs*.csv"],
            },
            "psm": {
                "label": "MSFragger psm.tsv",
                "names": ["MSFragger_psm.tsv", "psm.tsv"],
            },
            "peptide": {
                "label": "MSFragger peptide.tsv",
                "names": ["MSFragger_pep.tsv", "peptide.tsv"],
            },
        },
    },
    "GELF": {
        "label": "GlycoExplorer (Label-Free)",
        # A pGlyco LFQ matrix on its own, or one MSFragger file per run.
        "routes": [["pglyco"], ["runs"]],
        "slots": {
            "pglyco": {
                "label": "pGlyco LFQ matrix",
                "names": ["pGlycoDB.csv", "pGlycoDB-GP-FDR-Pro-Quant-Site*.txt",
                          "pGlycoDB*.csv", "pGlycoDB*.txt"],
            },
            "runs": {
                "label": "MSFragger runs, one per sample",
                "multi": True,
                "names": ["MSFragger_sample*.tsv", "*_sample*.tsv"],
            },
        },
    },
    "TP": {
        "label": "Total Proteome (TMT)",
        "slots": {
            "proteins": {
                "label": "Protein abundance table",
                "names": ["Protein_abundance.csv", "*Protein_abundance*.csv",
                          "*Protein*.csv", "*Protein*.xlsx"],
            },
        },
    },
    "TPLF": {
        "label": "Total Proteome (Label-Free)",
        "slots": {
            "proteins": {
                "label": "LFQ protein intensity table",
                "names": ["Protein_abundance_LFQ.xlsx", "*ProteinList*.xlsx",
                          "*Protein*.xlsx", "*Protein*.csv", "*Protein*.tsv"],
            },
        },
    },
    "GPI": {
        "label": "Glyco-Proteome Integrator",
        "slots": {
            "glyco": {
                "label": "Glycopeptide results",
                "names": ["diffexp_results-GlycoExplorer.csv", "*GlycoExplorer*.csv",
                          "*glyco*result*.csv"],
            },
            "protein": {
                "label": "Total protein results",
                "names": ["differential_all_results-TP.csv", "*results-TP*.csv",
                          "*differential*TP*.csv"],
            },
            "peptide": {
                "label": "Peptide-level export (optional, for occupancy)",
                "optional": True,
                "names": ["TP_PeptideGroups.csv", "*PeptideGroups*.csv",
                          "*PeptideGroups*.txt"],
            },
        },
    },
}


# =====================================================================
# Everything below is machinery. You should not need to change it.
# =====================================================================

def _root() -> Path:
    """
    The folder the app is running from, packaged build included.

    PyInstaller unpacks to a temporary folder and records it in
    sys._MEIPASS, so assets/ is not next to this source file there.
    """
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base)
    return Path(os.path.dirname(os.path.abspath(__file__)))


def example_dir(app_key: str) -> Path:
    """Where this app's example files live."""
    return _root() / "assets" / "example" / app_key


class _FallbackFile(io.BytesIO):
    """
    An example file dressed as an upload, used only when Streamlit's own
    UploadedFile cannot be built.

    The name here is the file's full path on disk, not just its last part.
    That is deliberate. Streamlit decides how to hash an argument by type,
    and anything that is a BytesIO carrying a .name is taken for a file on
    disk: it calls os.path.getmtime on that name. A bare file name is not a
    path, so that call raised "No such file or directory" and every cached
    function the file was passed to failed. A real path exists, so the stat
    succeeds, and .name still ends in .csv or .tsv for the readers that
    switch on the extension.
    """

    def __init__(self, path: Path, data: bytes, display_name: str):
        super().__init__(data)
        self.name = str(path)
        self.display_name = display_name
        self.size = len(data)
        self.source_path = str(path)
        self.type = _mime_for(display_name)

    def getvalue(self) -> bytes:
        position = self.tell()
        self.seek(0)
        data = super().read()
        self.seek(position)
        return data


def _read_example_bytes(path: Path):
    """
    The file's contents and the name to show for it.

    A large example may be stored zipped, because a hundred-megabyte CSV is
    not something to keep in a repository. Those are unpacked here, in
    memory, so the app receives the CSV and never learns it was zipped. A
    zip holding more than one file gives up its first real member.
    """
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return path.read_bytes(), path.name

    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.infolist()
                   if not m.is_dir() and not m.filename.startswith("__MACOSX/")
                   and not Path(m.filename).name.startswith("._")]
        if not members:
            raise ValueError(f"{path.name} is an empty zip.")
        member = members[0]
        return archive.read(member), Path(member.filename).name


def ExampleFile(path: Path):
    """
    An example file in the exact shape Streamlit gives an app for an upload.

    Streamlit's own UploadedFile is used when it can be built, because then
    the file is indistinguishable from one the user dropped in: it hashes
    the way Streamlit expects and every app reads it the way it already
    does. The BytesIO stand-in above is the fallback for a Streamlit whose
    internals have moved.
    """
    path = Path(path)
    data, display_name = _read_example_bytes(path)

    try:
        from streamlit.runtime.uploaded_file_manager import (
            UploadedFile, UploadedFileRec,
        )
        record = UploadedFileRec(
            file_id=f"example::{path}",
            name=display_name,
            type=_mime_for(display_name),
            data=data,
        )
        uploaded = UploadedFile(record, None)
        uploaded.source_path = str(path)
        uploaded.display_name = display_name
        return uploaded
    except Exception:
        return _FallbackFile(path, data, display_name)


def _mime_for(name: str) -> str:
    lowered = name.lower()
    if lowered.endswith(".csv"):
        return "text/csv"
    if lowered.endswith((".tsv", ".txt")):
        return "text/tab-separated-values"
    if lowered.endswith(".xlsx"):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return "application/octet-stream"


def _match(folder: Path, patterns) -> list:
    """
    Files in the folder matching the patterns, best first.

    An exact name wins over a glob, and the patterns are tried in the order
    the registry lists them, so a trimmed demo file is preferred to a full
    export when both are present.
    """
    if not folder.is_dir():
        return []
    present = sorted(p for p in folder.iterdir() if p.is_file())
    found = []
    for pattern in patterns:
        for path in present:
            if path in found:
                continue
            # A pattern also matches its zipped form, so a large example can
            # be stored as name.csv.zip without a second entry in the
            # registry. It is unpacked when it is loaded.
            names = [path.name]
            if path.suffix.lower() == ".zip":
                names.append(path.name[:-4])
            if any(n == pattern or fnmatch.fnmatch(n, pattern) for n in names):
                found.append(path)
        if found and "*" not in pattern and "?" not in pattern:
            break
    return found


def available(app_key: str) -> dict:
    """
    What this app's example folder actually holds, slot by slot.

    Returns {slot: [Path, ...]}. A slot with no match is absent, so a caller
    can tell a complete example set from a partial one.
    """
    spec = EXAMPLES.get(app_key)
    if not spec:
        return {}
    folder = example_dir(app_key)
    out = {}
    for slot, rule in spec["slots"].items():
        matches = _match(folder, rule.get("names", []))
        if not matches:
            continue
        out[slot] = matches if rule.get("multi") else matches[:1]
    return out


def missing_required(app_key: str) -> list:
    """
    What is still needed before this app's example will work.

    With routes, the example is complete as soon as any one route is, and
    what comes back is the shortest route still outstanding. Without them,
    it is simply every non-optional slot that has no file.
    """
    spec = EXAMPLES.get(app_key, {})
    found = available(app_key)
    routes = spec.get("routes")

    if routes:
        gaps = [[slot for slot in route if slot not in found] for route in routes]
        if any(not gap for gap in gaps):
            return []
        return min(gaps, key=len)

    return [slot for slot, rule in spec.get("slots", {}).items()
            if slot not in found and not rule.get("optional")]


def complete_route(app_key: str):
    """
    The slots of the route this example folder satisfies, or None.

    An app uses it to tell which way in the example takes, so it can
    preselect the matching pipeline rather than make the user guess.
    """
    spec = EXAMPLES.get(app_key, {})
    found = available(app_key)
    for route in spec.get("routes", []):
        if all(slot in found for slot in route):
            return list(route)
    return None


def load(app_key: str, slot: str):
    """
    One slot's example file, ready to pass where an upload is expected.

    Returns a list for a multi-file slot, a single file for the rest, and
    None when nothing matched.
    """
    spec = EXAMPLES.get(app_key, {}).get("slots", {}).get(slot, {})
    paths = available(app_key).get(slot, [])
    if not paths:
        return [] if spec.get("multi") else None
    files = [ExampleFile(p) for p in paths]
    return files if spec.get("multi") else files[0]


def load_all(app_key: str) -> dict:
    """Every slot that has a file, as uploads. {slot: file or [files]}."""
    return {slot: load(app_key, slot) for slot in available(app_key)}


def describe(app_key: str) -> list:
    """
    One line per slot, for showing the user what is about to be loaded.

    Each entry is (slot, label, [file names]).
    """
    spec = EXAMPLES.get(app_key, {}).get("slots", {})
    found = available(app_key)
    rows = []
    for slot, rule in spec.items():
        rows.append((slot, rule.get("label", slot),
                     [_display_name(p) for p in found.get(slot, [])]))
    return rows


def _display_name(path: Path) -> str:
    """What to call the file on screen: a zipped one is named by its contents."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return path.name
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if (not member.is_dir()
                        and not member.filename.startswith("__MACOSX/")
                        and not Path(member.filename).name.startswith("._")):
                    return Path(member.filename).name
    except Exception:
        pass
    return path.name


def slot_label(app_key: str, slot: str) -> str:
    return EXAMPLES.get(app_key, {}).get("slots", {}).get(slot, {}).get("label", slot)


# ---------------------------------------------------------------------
# Session-state side, shared by the apps
# ---------------------------------------------------------------------
STATE_KEY = "_example_files"


def set_loaded(session_state, app_key: str) -> dict:
    """Put this app's example files into session state and return them."""
    files = load_all(app_key)
    session_state[STATE_KEY] = {"app": app_key, "files": files}
    return files


def clear_loaded(session_state) -> None:
    session_state.pop(STATE_KEY, None)


def loaded(session_state, app_key: str, slot: str):
    """
    The example file for this slot if one is loaded, else None.

    An app calls this where it would otherwise find an uploader empty, so
    the example behaves exactly like something the user dropped in.
    """
    state = session_state.get(STATE_KEY) or {}
    if state.get("app") != app_key:
        return None
    value = (state.get("files") or {}).get(slot)
    if value is None:
        return None
    # Handed out more than once across reruns, so rewind before each use.
    for item in (value if isinstance(value, list) else [value]):
        try:
            item.seek(0)
        except Exception:
            pass
    return value


def is_loaded(session_state, app_key: str) -> bool:
    return (session_state.get(STATE_KEY) or {}).get("app") == app_key


def render_loader(app_key: str, *, container=None, key_prefix: str = "ex"):
    """
    The "Load example data" control, drawn the same way in every app.

    The apps used to offer the example files as downloads, so trying one
    meant saving four files and then uploading them again. This loads them
    straight in. Returns True while an example is loaded.
    """
    import streamlit as st

    target = container if container is not None else st
    spec = EXAMPLES.get(app_key)
    if not spec:
        return False

    folder = example_dir(app_key)
    rows = describe(app_key)
    missing = missing_required(app_key)

    if not folder.is_dir() or not any(names for _, _, names in rows):
        target.caption(
            f"No example files found. Put them in `assets/example/{app_key}/`; "
            "the names they may take are listed in `example_data.py`."
        )
        return False

    if is_loaded(st.session_state, app_key):
        target.success("Example data loaded.", icon=":material/science:")
        if target.button("Clear example data", key=f"{key_prefix}_clear_{app_key}",
                         width="stretch"):
            clear_loaded(st.session_state)
            st.rerun()
        return True

    present = [(label, names) for _, label, names in rows if names]
    target.caption(
        "Loads a small dataset so the workflow can be run end to end without "
        "your own files:\n\n"
        + "\n".join(f"- {label}: `{'`, `'.join(names)}`" for label, names in present)
    )

    if missing:
        target.warning(
            "This example is incomplete; it still needs "
            + ", ".join(slot_label(app_key, slot) for slot in missing) + ".",
            icon=":material/warning:",
        )
        return False

    if target.button("Load example data", key=f"{key_prefix}_load_{app_key}",
                     icon=":material/science:", width="stretch"):
        set_loaded(st.session_state, app_key)
        st.rerun()
    return False