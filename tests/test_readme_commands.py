"""Every CLI command has a row in the command table in docs/DETAILS.md, so a new
command cannot ship undocumented."""
from pathlib import Path

from turkish_rag_eval.cli import COMMANDS

DETAILS = (Path(__file__).resolve().parents[1] / "docs" / "DETAILS.md").read_text(encoding="utf-8")


def test_every_command_has_a_row_in_the_details_table():
    missing = [name for name in COMMANDS if f"| `{name}` |" not in DETAILS]
    assert not missing, missing
