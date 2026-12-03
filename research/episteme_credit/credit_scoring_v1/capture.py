"""Local capture hook. Its input is the minimized, paired evaluation artifact."""

from pathlib import Path

from episteme.domains import api


def capture(source):
    file = Path(source) / "paired.json"
    if not file.is_file() or file.is_symlink() or file.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("expected a bounded paired.json file")
    return api.CaptureBundle(
        pack_id="credit_scoring_v1", pack_version="1", source_label="aligned-credit-predictions",
        files={"paired.json": file.read_bytes()},
        audit={"data_role": "previously_opened_discovery", "row_identifiers_included": False})
