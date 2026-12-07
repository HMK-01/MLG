from pathlib import Path


def test_constitution_and_structure_exist() -> None:
    """Verify core Phase 0 project files exist."""
    assert Path("docs/spec/CONSTITUTION.md").is_file()
    assert Path("docs/spec/TRACEABILITY.md").is_file()
    assert Path("docs/GLOSSARY.md").is_file()
    assert Path("docs/TROUBLESHOOTING.md").is_file()
    assert Path("PROGRESS.md").is_file()
