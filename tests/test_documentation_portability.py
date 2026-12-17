"""Regression checks for repository Markdown portability and link integrity."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]

_FENCE_RE = re.compile(r"(^|\n)([`~]{3,})[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_FILE_URI_RE = re.compile(r"file:///[^\s)\]>\"'`]*", re.IGNORECASE)
_WINDOWS_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/:])([A-Za-z]:[/\\][^\s)\]>\"'`]+)"
)
_EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:")


def _strip_fenced_code_blocks(text: str) -> str:
    """Replace fenced code blocks with line-preserving blanks to avoid false positives."""

    def _blank(match: re.Match[str]) -> str:
        prefix = match.group(1)
        body = match.group(0)[len(prefix):]
        return prefix + "\n" * body.count("\n")

    return _FENCE_RE.sub(_blank, text)


def _extract_heading_slugs(text: str) -> set[str]:
    """Compute GitHub-compatible Markdown heading anchor slugs."""
    stripped = _strip_fenced_code_blocks(text)
    slugs: set[str] = set()
    counts: dict[str, int] = {}

    for match in _HEADING_RE.finditer(stripped):
        raw = match.group(1).strip().lower()
        cleaned = re.sub(r"[`*_~]", "", raw)
        cleaned = re.sub(r"[^\w\s-]", "", cleaned)
        base = re.sub(r"\s+", "-", cleaned).strip("-")
        if not base:
            continue
        seen = counts.get(base, 0)
        counts[base] = seen + 1
        slug = base if seen == 0 else f"{base}-{seen}"
        slugs.add(slug)

    return slugs


def _iter_target_markdown_files(repo_root: Path = ROOT) -> list[Path]:
    """Return tracked (or existing) README.md, docs/**/*.md, and reports/**/*.md paths."""
    candidates: list[Path] = []
    readme = repo_root / "README.md"
    if readme.exists():
        candidates.append(readme)
    for folder in ("docs", "reports"):
        directory = repo_root / folder
        if directory.exists():
            candidates.extend(sorted(directory.rglob("*.md")))

    try:
        proc = subprocess.run(
            ["git", "ls-files", "README.md", "docs", "reports"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            tracked = {
                (repo_root / line.strip()).resolve()
                for line in proc.stdout.splitlines()
                if line.strip().endswith(".md")
            }
            candidates = [path for path in candidates if path.resolve() in tracked]
    except OSError:
        pass

    return candidates


def _clean_link_target(raw_target: str) -> str:
    """Normalise a Markdown link destination, stripping optional title and angle brackets."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")].strip()
    parts = target.split(None, 1)
    if len(parts) == 2 and parts[1].lstrip().startswith(('"', "'", "(")):
        return parts[0]
    return target


def find_forbidden_local_paths(text: str, relative_file: str) -> list[str]:
    """Return failure descriptions for file:/// URIs or absolute Windows paths in Markdown."""
    findings: list[str] = []
    outside_fences = _strip_fenced_code_blocks(text)
    prose_without_inline_code = _INLINE_CODE_RE.sub("", outside_fences)

    for line_no, prose_line in enumerate(
        prose_without_inline_code.splitlines(),
        start=1,
    ):
        for match in _FILE_URI_RE.finditer(prose_line):
            findings.append(f"{relative_file}:{line_no}: local URI '{match.group(0)}'")
        for match in _WINDOWS_ABS_PATH_RE.finditer(prose_line):
            findings.append(
                f"{relative_file}:{line_no}: absolute Windows path '{match.group(1)}'"
            )

    return findings


def find_broken_relative_links(
    text: str,
    md_path: Path,
    repo_root: Path = ROOT,
) -> list[str]:
    """Validate relative file links and heading anchors inside a Markdown document."""
    findings: list[str] = []
    outside_fences = _strip_fenced_code_blocks(text)
    outside_inline = _INLINE_CODE_RE.sub("", outside_fences)

    try:
        rel_display = md_path.relative_to(repo_root).as_posix()
    except ValueError:
        rel_display = str(md_path)

    same_file_slugs: set[str] | None = None

    for line_no, line in enumerate(outside_inline.splitlines(), start=1):
        for match in _LINK_RE.finditer(line):
            target = _clean_link_target(match.group(1))
            if not target or target.lower().startswith(_EXTERNAL_SCHEMES):
                continue

            if target.lower().startswith("file:"):
                findings.append(f"{rel_display}:{line_no}: non-portable link '{target}'")
                continue

            if target.startswith("#"):
                anchor = target[1:].lower()
                if same_file_slugs is None:
                    same_file_slugs = _extract_heading_slugs(text)
                if anchor not in same_file_slugs:
                    findings.append(
                        f"{rel_display}:{line_no}: missing in-page anchor '{target}'"
                    )
                continue

            path_part, _, anchor_part = target.partition("#")
            if Path(path_part).is_absolute() or PureWindowsPath(path_part).drive:
                findings.append(
                    f"{rel_display}:{line_no}: absolute path link '{target}'"
                )
                continue

            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                findings.append(
                    f"{rel_display}:{line_no}: broken relative link '{target}'"
                )
                continue

            if anchor_part and resolved.suffix.lower() == ".md":
                target_slugs = _extract_heading_slugs(resolved.read_text(encoding="utf-8"))
                if anchor_part.lower() not in target_slugs:
                    findings.append(
                        f"{rel_display}:{line_no}: missing target anchor '{target}'"
                    )

    return findings


def test_markdown_files_contain_no_local_file_uris_or_windows_paths():
    md_files = _iter_target_markdown_files()
    assert md_files, "Expected Markdown documentation files in README.md, docs/, or reports/."

    all_findings: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        rel_display = md_path.relative_to(ROOT).as_posix()
        all_findings.extend(find_forbidden_local_paths(text, rel_display))

    assert not all_findings, (
        "Non-portable local URIs or Windows paths found in documentation:\n"
        + "\n".join(all_findings)
    )


def test_markdown_relative_links_and_anchors_resolve():
    md_files = _iter_target_markdown_files()
    assert md_files, "Expected Markdown documentation files in README.md, docs/, or reports/."

    all_findings: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        all_findings.extend(find_broken_relative_links(text, md_path))

    assert not all_findings, (
        "Broken Markdown relative links or anchors detected:\n"
        + "\n".join(all_findings)
    )


def test_portability_validator_ignores_code_and_external_links_while_catching_defects(tmp_path):
    target_doc = tmp_path / "linked.md"
    target_doc.write_text("# Target Heading\n", encoding="utf-8")

    valid_md = tmp_path / "valid.md"
    valid_text = (
        "# Main Title\n\n"
        "See [Overview](#main-title), [Linked](linked.md#target-heading), and "
        "[External](https://example.com/a#b).\n"
        "Inline code `[not a link](missing.md)`, `file:///d:/inline/example.md`, "
        "and `C:\\temp\\example` are ignored.\n"
        "Ordinary prose like Part C: summary is allowed.\n\n"
        "```powershell\n"
        "cd D:\\masai\\zomato-order-intelligence\n"
        "echo file:///d:/fenced/example.md\n"
        "```\n"
    )
    assert find_forbidden_local_paths(valid_text, "valid.md") == []
    assert find_broken_relative_links(valid_text, valid_md, repo_root=tmp_path) == []

    bad_md = tmp_path / "bad.md"
    bad_text = (
        "# Intro\n"
        "Broken [missing](does_not_exist.md), bad [anchor](#nope), "
        "[local](file:///d:/repo/file.py), prose URI file:///d:/prose/ref.md, "
        "and prose path D:\\masai\\secret.txt.\n"
    )
    path_findings = find_forbidden_local_paths(bad_text, "bad.md")
    link_findings = find_broken_relative_links(bad_text, bad_md, repo_root=tmp_path)
    assert len(path_findings) == 3
    assert any("file:///d:/prose/ref.md" in item for item in path_findings)
    assert any("file:///d:/repo/file.py" in item for item in path_findings)
    assert any("D:\\masai\\secret.txt" in item for item in path_findings)
    assert len(link_findings) == 3
