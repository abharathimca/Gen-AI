import ast
import re
from pathlib import Path

def read_python_file(path):
    """Read a .py file as text (tolerates odd encodings and Windows line endings)."""
    try:
        source = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        source = Path(path).read_text(encoding="latin-1")
    return source.replace("\r\n", "\n").replace("\r", "\n").strip()


def chunk_python(source, filename, max_chars=2000):
    """Split Python source by structure: one chunk per top-level function/class,
    plus one chunk for module-level code (imports, constants, scripts).
    Oversized classes are split per method. Falls back to line windows if the
    file has a syntax error. Every chunk starts with a header naming file + symbol,
    which helps the embedding model match questions like 'where is X defined?'."""
    lines = source.splitlines()

    def make(label, start, end):  # 1-based, inclusive
        body = "\n".join(lines[start - 1:end]).strip()
        return f"# file: {filename} | {label} | lines {start}-{end}\n{body}"

    def windows(start, end, label):  # split big blocks into ~max_chars pieces
        out, buf, buf_start = [], [], start
        for n in range(start, end + 1):
            buf.append(lines[n - 1])
            if sum(len(l) + 1 for l in buf) >= max_chars:
                out.append(make(label, buf_start, n))
                buf, buf_start = [], n + 1
        if buf and "".join(buf).strip():
            out.append(make(label, buf_start, end))
        return out

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return windows(1, len(lines), "unparsed"), "python-lines-fallback"

    chunks, covered = [], set()
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        # include decorators in the chunk
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = node.end_lineno
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        label = f"{kind} {node.name}"
        covered.update(range(start, end + 1))
        size = sum(len(l) + 1 for l in lines[start - 1:end])
        if size <= max_chars:
            chunks.append(make(label, start, end))
        elif isinstance(node, ast.ClassDef):
            # big class: header + one chunk per method
            first_method = min((m.lineno for m in node.body
                                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))),
                               default=end + 1)
            chunks.extend(windows(start, max(start, first_method - 1), label))
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start = min([m.lineno] + [d.lineno for d in m.decorator_list])
                    chunks.extend(windows(m_start, m.end_lineno, f"{label}.{m.name}"))
        else:
            chunks.extend(windows(start, end, label))

    # module-level leftovers (imports, constants, top-level script code)
    rest = [n for n in range(1, len(lines) + 1) if n not in covered]
    if rest and "".join(lines[n - 1] for n in rest).strip():
        text = "\n".join(lines[n - 1] for n in rest).strip()
        chunks.insert(0, f"# file: {filename} | module-level code\n{text}"[:max_chars * 2])
    return chunks, "python-ast"


# ---------- helpers for .txt and .md files ----------
def read_text_file(path):
    """Read a text/markdown file (handles BOM, odd encodings, Windows line endings)."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)       # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank-line runs
    return text.strip()


def _split_long(text, max_chars):
    """Split one oversized block into pieces <= max_chars (sentences, then words)."""
    if len(text) <= max_chars:
        return [text]
    pieces, buf = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        while len(sent) > max_chars:                 # one giant sentence: cut on words
            cut = sent.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if buf:
                pieces.append(buf); buf = ""
            pieces.append(sent[:cut].strip()); sent = sent[cut:].strip()
        if len(buf) + len(sent) + 1 > max_chars and buf:
            pieces.append(buf); buf = ""
        buf = f"{buf} {sent}".strip()
    if buf:
        pieces.append(buf)
    return pieces


def _pack_blocks(blocks, max_chars):
    """Greedily join paragraph blocks into chunks of up to max_chars."""
    chunks, buf = [], ""
    for b in blocks:
        for piece in _split_long(b, max_chars):
            if buf and len(buf) + len(piece) + 2 > max_chars:
                chunks.append(buf); buf = ""
            buf = f"{buf}\n\n{piece}".strip()
    if buf:
        chunks.append(buf)
    return chunks


def chunk_plain_text(source, filename, max_chars=1500):
    """.txt: pack whole paragraphs into chunks; never cuts mid-paragraph unless needed."""
    blocks = [p.strip() for p in re.split(r"\n\s*\n", source) if p.strip()]
    parts = _pack_blocks(blocks, max_chars)
    return [f"# file: {filename} | part {i + 1}/{len(parts)}\n{p}"
            for i, p in enumerate(parts)], "text-paragraphs"


def chunk_markdown(source, filename, max_chars=1500, min_chars=200):
    """.md: split by heading sections and keep the heading path ('A > B > C') on every
    chunk. Fenced code blocks are never mistaken for headings and stay in one piece.
    Tiny sections are merged into the next one; big sections are split by paragraph."""
    source = re.sub(r"\A---\n.*?\n---\n", "", source, flags=re.S)   # drop YAML front matter
    sections, path, body, in_fence = [], [], [], False

    def flush():
        text = "\n".join(body).strip()
        if text:
            sections.append((" > ".join(path) or "(intro)", text))
        body.clear()

    for line in source.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[:level - 1] + [m.group(2)]
        else:
            body.append(line)
    flush()

    chunks, pending = [], []
    for i, (title, text) in enumerate(sections):
        pending.append((title, text))
        if sum(len(t) for _, t in pending) < min_chars and i < len(sections) - 1:
            continue                                       # too small: merge into next section
        if len(pending) == 1:
            title, text = pending[0]
        else:                                              # merged: keep each part's own title inline
            text = "\n\n".join(f"[{t}]\n{x}" for t, x in pending)
            title = pending[-1][0]
        pending = []
        # keep fenced code blocks atomic when splitting into paragraphs
        blocks, cur, fence = [], [], False
        for line in text.split("\n"):
            if re.match(r"^\s*(```|~~~)", line):
                fence = not fence
            if not line.strip() and not fence and cur:
                blocks.append("\n".join(cur)); cur = []
            elif line.strip() or fence:
                cur.append(line)
        if cur:
            blocks.append("\n".join(cur))
        for piece in _pack_blocks(blocks, max_chars):
            chunks.append(f"# file: {filename} | section: {title}\n{piece}")
    return chunks, "markdown-headings"
