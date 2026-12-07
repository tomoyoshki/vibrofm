"""MkDocs hooks: keep the Markdown readable on GitHub and make its links work on the website.

The pages link to code with repository-relative paths such as `../vibrofm/engine/metrics.py`, which
work when browsing docs/ on GitHub. On the website those files do not exist, so:

- links to source files and folders (including scripts under docs/) become GitHub URLs
  (`repo_url` + `extra.source_ref`);
- links to notebooks point at the rendered notebook pages (docs/notebooks is a symlink to ../notebooks; the
  appendices are in notebooks/appendix/);
- inside the rendered notebooks, links to docs pages, to other notebooks and to images in docs/assets/ point at
  the site's pages and files, and links to other files of the repository (such as scripts) become GitHub URLs;
- the diagrams embedded in the notebooks are replaced by the SVG of the same name in docs/assets/, whose text and
  colors follow the page (see docs/scripts/diagrams.py).

The home page is shown without the two sidebars. Setting that here keeps YAML front matter out of
docs/README.md, which GitHub would show as a table.
"""

import base64
import html as html_lib
import posixpath
import re
from pathlib import Path

LINK = re.compile(r"\]\(([^)\s]+)\)")
EMBEDDED = re.compile(r'<p>\s*<img alt="([^"]*)" src="data:image/png;base64,([^"]+)"\s*/?>\s*</p>')


def _source_url(config, repo_path):
    base = config["repo_url"].rstrip("/")
    ref = config["extra"].get("source_ref", "main")
    kind = "tree" if repo_path.endswith("/") or "." not in posixpath.basename(repo_path.split("#")[0]) else "blob"
    return f"{base}/{kind}/{ref}/{repo_path}"


def on_page_markdown(markdown, page, config, files):
    page_dir = posixpath.dirname(page.file.src_uri)  # relative to docs/
    if page.file.src_uri == "README.md":
        page.meta["hide"] = ["navigation", "toc"]

    def fix(match):
        target = match.group(1)
        if "://" in target or target.startswith(("#", "mailto:")):
            return match.group(0)
        path, _, anchor = target.partition("#")
        # where the link points, relative to the repository root
        repo_path = posixpath.normpath(posixpath.join("docs", page_dir, path))
        if path.endswith("/"):
            repo_path += "/"
        if repo_path.startswith("docs/") and not repo_path.endswith(".py"):
            return match.group(0)  # another docs page or image: MkDocs handles it
        # scripts under docs/ are excluded from the site, so they are linked on GitHub like other code
        if repo_path.startswith("notebooks/") and repo_path.endswith(".ipynb"):
            rel = posixpath.relpath(repo_path, page_dir or ".")
            return f"]({rel}{'#' + anchor if anchor else ''})"
        return f"]({_source_url(config, repo_path)}{'#' + anchor if anchor else ''})"

    return LINK.sub(fix, markdown)


def _diagrams(config):
    """{bytes of a PNG in docs/assets: the SVG next to it}."""
    assets = Path(config["docs_dir"], "assets")
    return {svg.with_suffix(".png").read_bytes(): svg.read_text() for svg in assets.rglob("*.svg") if svg.with_suffix(".png").exists()}


def _use_svg(html, config):
    """Replace every embedded picture that has an SVG version."""
    diagrams = _diagrams(config)

    def swap(match):
        alt, data = match.groups()
        svg = diagrams.get(base64.b64decode(html_lib.unescape(data)))
        if svg is None:
            return match.group(0)
        labeled = svg.replace("<svg ", f'<svg aria-label="{alt}" ', 1)
        return f'<div class="diagram-box">{labeled}</div>'

    return EMBEDDED.sub(swap, html)


NOTEBOOK_LINK = re.compile(r'(href|src)="((?![a-z]+:|#|/)[^"#]+)(#[^"]*)?"')


def on_page_content(html, page, config, files):
    """Rendered notebooks are HTML that MkDocs does not rewrite; fix their relative links.

    A link is relative to the notebook's folder in the repository (notebooks/ or notebooks/appendix/). It becomes
    the matching page of the site: docs/<page>.md -> <page>/, notebooks/<name>.ipynb -> notebooks/<name>/,
    docs/assets/... -> assets/..., and any other repository file (such as a script under docs/) -> its GitHub URL.
    """
    if not page.file.src_uri.startswith("notebooks/"):
        return html
    source_dir = posixpath.dirname(page.file.src_uri)  # docs/notebooks is a symlink to ../notebooks
    to_root = "../" * page.url.count("/")  # from this page's address to the site's root

    def fix(match):
        attr, target, anchor = match.group(1), match.group(2), match.group(3) or ""
        repo_path = posixpath.normpath(posixpath.join(source_dir, target))
        if repo_path.startswith("docs/") and repo_path.endswith(".md"):
            page_path = repo_path[len("docs/"):-len(".md")]
            page_path = "" if page_path == "README" else page_path + "/"
            return f'{attr}="{to_root}{page_path}{anchor}"'
        if repo_path.startswith("notebooks/") and repo_path.endswith(".ipynb"):
            return f'{attr}="{to_root}{repo_path[:-len(".ipynb")]}/{anchor}"'
        if repo_path.startswith("docs/assets/"):
            return f'{attr}="{to_root}{repo_path[len("docs/"):]}"'
        if not repo_path.startswith("..") and "." in posixpath.basename(repo_path):  # code and other files: GitHub
            return f'{attr}="{_source_url(config, repo_path)}{anchor}"'
        return match.group(0)

    return _use_svg(NOTEBOOK_LINK.sub(fix, html), config)
