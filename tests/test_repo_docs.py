from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_claude_md_matches_agents_md():
    # AGENTS.md says to keep them in sync; Phase 3 review caught them drifting.
    assert (ROOT / "CLAUDE.md").read_text() == (ROOT / "AGENTS.md").read_text()
