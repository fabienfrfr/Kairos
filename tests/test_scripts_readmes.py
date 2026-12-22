"""The scripts folder readmes exist and every backticked scripts/... path inside them resolves."""

import re
from pathlib import Path

_ROOT = Path(__file__).parents[1]
FAMILIES = ("data", "experiments", "training", "setup")


def test_every_family_folder_has_a_readme():
    for family in FAMILIES:
        assert (_ROOT / "scripts" / family / "readme.md").is_file(), f"missing scripts/{family}/readme.md"


def test_index_links_to_every_family_readme():
    index = (_ROOT / "scripts" / "readme.md").read_text(encoding="utf-8")
    for family in FAMILIES:
        assert f"{family}/readme.md]" in index, f"index does not link scripts/{family}/readme.md"


def test_each_family_readme_mentions_every_script():
    for family in FAMILIES:
        text = (_ROOT / "scripts" / family / "readme.md").read_text(encoding="utf-8")
        for script in sorted((_ROOT / "scripts" / family).iterdir()):
            if script.suffix in {".py", ".sh"}:
                assert f"`{script.name}`" in text, f"{family} readme does not mention {script.name}"


def test_full_script_paths_exist_on_disk():
    pattern = r"scripts/(?:data|experiments|training|setup)/[\w./-]+"
    files = [_ROOT / "scripts" / "readme.md"] + [_ROOT / "scripts" / family / "readme.md" for family in FAMILIES]
    checked = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in re.findall(pattern, text):
            assert (_ROOT / match).exists(), f"{path.name}: {match} does not exist"
            checked += 1
    assert checked >= 3, "the readmes should carry full scripts/... command examples"
