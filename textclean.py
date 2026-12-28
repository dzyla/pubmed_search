"""
Readable text from titles and abstracts: LaTeX, HTML/JATS tags, entities, literal "\\n",
glued section headings and invisible characters. No dependencies.

    readable(text)          for the page, from whatever a source stored
    element_text(node)      an XML node with inline markup (PubMed) -> text

This is for readers: cleaner text did not rank better in tests (PubMed: no difference; arXiv with
LaTeX: MRR 0.641 cleaned, 0.649 as stored), so other sources need no re-embedding for it.

LaTeX is converted, not deleted: "$\\alpha_{1}\\leq 10^{-3}$" -> "α1 ≤ 10⁻³". Money is left alone.
"""
import html
import re
import unicodedata

_SYMBOLS = {
    **{n: c for n, c in zip(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi "
        "omega".split(), "αβγδεζηθικλμνξπρστυφχψω")},
    **{n: c for n, c in zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ")},
    "varepsilon": "ε", "vartheta": "θ", "varphi": "φ", "varrho": "ρ", "varsigma": "ς", "upmu": "μ", "textmu": "μ",
    "le": "≤", "leq": "≤", "leqslant": "≤", "ge": "≥", "geq": "≥", "geqslant": "≥", "ne": "≠", "neq": "≠", "ll": "≪",
    "gg": "≫", "lt": "<", "gt": ">", "sim": "~", "simeq": "≃", "approx": "≈", "cong": "≅", "equiv": "≡", "propto": "∝",
    "lesssim": "≲", "gtrsim": "≳", "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "div": "÷", "ast": "*", "star": "*",
    "circ": "°", "degree": "°", "bullet": "•", "dagger": "†", "infty": "∞", "partial": "∂", "nabla": "∇", "sum": "∑",
    "prod": "∏", "int": "∫", "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩",
    "forall": "∀", "exists": "∃", "to": "→", "rightarrow": "→", "longrightarrow": "→", "leftarrow": "←",
    "leftrightarrow": "↔", "Rightarrow": "⇒", "Leftrightarrow": "⇔", "mapsto": "→", "uparrow": "↑", "downarrow": "↓",
    "otimes": "⊗", "oplus": "⊕", "wedge": "∧", "vee": "∨", "perp": "⊥", "top": "⊤", "bot": "⊥", "parallel": "∥", "langle": "⟨", "rangle": "⟩",
    "ell": "ℓ", "hbar": "ħ", "Re": "Re", "Im": "Im", "prime": "′", "emptyset": "∅", "setminus": "\\", "mid": "|",
    "vert": "|", "Vert": "‖", "|": "‖", "ldots": "…", "dots": "…", "cdots": "…", "dotsc": "…", "AA": "Å", "aa": "å",
    "o": "ø", "O": "Ø", "ss": "ß", "ae": "æ", "AE": "Æ", "oe": "œ", "l": "ł", "L": "Ł", "i": "i", "S": "§",
    "quad": " ", "qquad": " ", "newline": " ", "par": " ", "item": " • ",
}
_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304", ".": "\u0307",
            "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b", "r": "\u030a", "k": "\u0328"}
_FUNCTIONS = set("""log ln exp sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan max min sup inf lim limsup
liminf det dim ker deg gcd arg Pr hom mod bmod""".split())
_WITHOUT_ARGUMENT = {"cite", "citep", "citet", "citealp", "label", "ref", "eqref", "footnote", "vspace", "hspace",
                     "color", "begin", "end", "documentclass", "usepackage", "setlength"}
_SUPERSCRIPT = str.maketrans("0123456789+-−–()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻⁽⁾ⁿ")
_RELATIONS = set("≤≥≠≪≫~≃≈≅≡∝≲≳∈∉⊂⊆→←↔⇒⇔")          # written with spaces around them
_EXPONENT = re.compile(r"[+\-−–]?\d+")
_ARG = r"\{((?:[^{}]|\{[^{}]*\})*)\}"             # {...} with one level of braces inside


def _superscript(before: str, content: str) -> str:
    """An exponent after a number changes its value, so it stays visible: 10⁻³. Others are plain: Ca2+, m2."""
    content = content.strip()
    if _EXPONENT.fullmatch(content) and re.search(r"\d\)?\s*$", before):
        return content.translate(_SUPERSCRIPT)
    return content


def _power(m) -> str:
    """A superscript inside a formula: x², 10⁻³, 2^n."""
    content = m[1].strip()
    if not content or content in "*′'°":
        return content
    raised = content.translate(_SUPERSCRIPT)
    return raised if _EXPONENT.fullmatch(content) or content in "+-−" else \
        f"^{content}" if len(content) == 1 else f"^({content})" if m.string[:m.start()].strip() else content


def _command(m) -> str:
    name = m.group(1)
    if name in _SYMBOLS:
        c = _SYMBOLS[name]
        spaced = m[0][-1].isspace() and m.string[:m.start()][-1:].isspace()        # "K_m \\times P_n"
        return f" {c} " if c in _RELATIONS else c + " " if spaced else c
    if name in _FUNCTIONS:
        return name + (" " if m.string[m.end():m.end() + 1].isalnum() else "")
    return " " if name in _WITHOUT_ARGUMENT else ""       # fonts, spacing and unknown commands leave their argument


def latex_to_text(s: str) -> str:
    """Plain Unicode for a piece of LaTeX (the part between dollar signs, or a text with commands)."""
    s = re.sub(r"\\begin\{(?:document|equation|align|math)\*?\}|\\end\{\w+\*?\}", " ", s)
    s = re.sub(r"\\(?:documentclass|usepackage|setlength)(?:\[[^\]]*\])?(?:\{[^{}]*\})+", " ", s)
    s = re.sub(r"~?\\(?:cite[a-z]*|label|ref|eqref|vspace|hspace)\*?(?:\[[^\]]*\])*\{[^{}]*\}", "", s)
    s = re.sub(r"\\href\{[^{}]*\}", "", s)
    s = re.sub(r"""\\(['`^"~=.])\s*\{?\\?([A-Za-z])\}?|\\([cvuHrk])\{([A-Za-z])\}""",
               lambda m: unicodedata.normalize("NFC", (m[2] or m[4]) + _ACCENTS[m[1] or m[3]]).replace("i\u0307", "i"), s)
    s = re.sub(r"\\[,;:!> ]|\\\\", " ", s)
    s = re.sub(r"\\([%&#_$])", r"\1", s)
    s = re.sub(r"\\[{}]", lambda m: "\ue000" if m[0] == "\\{" else "\ue001", s)       # real braces, put back below
    s = re.sub(r"\^\s*(?:\{\s*)?\\(?:circ|degree)\s*\}?", "°", s)
    for _ in range(6):                                     # innermost braces first
        before = s
        s = re.sub(r"\\[dt]?frac\s*" + _ARG + r"\s*" + _ARG, lambda m: f"{m[1].strip()}/{m[2].strip()}", s)
        s = re.sub(r"\\sqrt\s*(?:\[[^\]]*\])?" + _ARG, lambda m: f"√{m[1]}" if len(m[1]) < 2 else f"√({m[1]})", s)
        s = re.sub(r"\\([A-Za-z]+)\*?\s*\{([^{}]*)\}", lambda m: (_command(m) + " " + m[2]) if m[1] in _SYMBOLS else m[2], s)
        s = re.sub(r"\^\{([^{}]*)\}", lambda m: _power(m) if "\\" not in m[1] else m[0], s)
        s = re.sub(r"_\{([^{}]*)\}", lambda m: m[1] if "\\" not in m[1] else m[0], s)
        s = re.sub(r"(?<![\\\w^_])\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\([A-Za-z]+)\s?", _command, s) if s == before else s
        if s == before:
            break
    s = re.sub(r"\\([A-Za-z]+)\s?", _command, s)
    s = re.sub(r"\^([0-9+\-−*′]|[A-Za-z](?![\w(]))", _power, s)
    s = re.sub(r"_(\w)", r"\1", s)
    s = re.sub(r"[{}\\]", "", s)
    return s.replace("\ue000", "{").replace("\ue001", "}")


_MATH = re.compile(r"\$\$([^$]{1,600})\$\$|(?<!\\)\$([^$]{1,400}?)(?<!\\)\$|\\\((.{1,400}?)\\\)|\\\[(.{1,600}?)\\\]", re.DOTALL)
_SIMPLE_MATH = re.compile(r"(?!\d[\d,.]*\s)[A-Za-z0-9=+\-*/<>|()\[\],.:;'!]{1,40}(?: ?[=<>+\-*/,] ?[A-Za-z0-9()|.']{1,20}){0,8}")


def _math(m) -> str:
    if m[2] is None:
        return latex_to_text(m[1] or m[3] or m[4])
    inner = re.sub(r"(?<!\\)%\s", "", m[2])               # a comment sign left at a line end
    if re.search(r"\\[A-Za-z,;!{}%]|[\^_{]", inner):
        return latex_to_text(inner)
    # "$250 for ... $312" is money; "$n$", "$N=4$" and "$3$" are formulas
    if _SIMPLE_MATH.fullmatch(inner.strip()) and inner == inner.strip() and not inner.endswith((",", "(", "-", "/")):
        return inner
    if re.fullmatch(r"\s*[b-zB-Z]-?\s*|[A-Za-z]{1,3}-|[-+]", inner):        # "$ p $-convergent", "$d-$dimensional"
        return inner.strip()
    return m[0]


_BLOCK = r"(?:p|div|br|sec|title|li|list-item|list|pre|h\d|tr|td)"
_INLINE = r"(?:sup|sub|inf|i|b|u|em|strong|italic|bold|span|sc|tt|small|a|font|ext-link|xref|monospace|underline|roman|math|mml:\w+|tex-math|inline-formula|named-content|styled-content)"
_SUP_TAG = re.compile(r"\s*<(?:jats:)?sup>\s*([^<>]{1,40}?)\s*</(?:jats:)?sup>", re.IGNORECASE)
_BLOCK_TAG = re.compile(rf"</?(?:jats:)?{_BLOCK}(?:\s[^<>]{{0,200}})?/?>", re.IGNORECASE)
_INLINE_TAG = re.compile(rf"</?(?:jats:)?{_INLINE}(?:\s[^<>]{{0,300}})?/?>", re.IGNORECASE)
_LITERAL_NEWLINE = re.compile(r"\\[nr](?=[A-Z0-9\s\\•(]|$)")
_ENTITY = re.compile(r"&(?:#\d{1,6}|#[xX][0-9a-fA-F]{1,6}|[a-zA-Z]{2,8}\d?);")
# Glyphs of the publishers' own fonts (private code points) whose meaning is known
_PRIVATE = {"\uf8ff": "–", "\uf8fe": "=", "\uf0b3": "≥", "\uf0a3": "≤", "\uf0b1": "±", "\uf061": "α", "\uf062": "β",
            "\uf067": "γ", "\uf06d": "μ", "\uf044": "Δ", "\uf0b0": "°", "\uf0b4": "×", "\uf02d": "-", "\uf03d": "="}
_ODD = str.maketrans({**_PRIVATE, "∼": "~", "℃": "°C", "µ": "μ", "‐": "-", "‑": "-"})


def clean_characters(text: str) -> str:
    """Composed characters, ordinary spaces, no invisible ones; line breaks are kept."""
    text = unicodedata.normalize("NFC", text.translate(_ODD))
    return "".join(c if c == "\n" else " " if c.isspace() else c for c in text
                   if c.isspace() or c.isprintable())


def strip_markup(text: str) -> str:
    """Without tags and entities. Only known tags go: 'p <0.05 and age >65' stays as it is."""
    for _ in range(3):                                      # some sources escape their markup twice
        before = text
        text = _SUP_TAG.sub(lambda m: _superscript(m.string[:m.start()], m[1]), text)
        text = _INLINE_TAG.sub("", _BLOCK_TAG.sub(" ", text))
        text = _ENTITY.sub(lambda m: html.unescape(m[0]), text)
        if text == before:
            break
    return text


def clean(text, latex=True) -> str:
    """Tags, entities, LaTeX and odd characters resolved; line breaks between sections kept."""
    text = "" if text is None else str(text)
    if text in ("nan", "None"):
        return ""
    if "<" in text or "&" in text:
        text = strip_markup(text)
    if "\\" in text or "$" in text or "^{" in text or "_{" in text:
        if latex:
            text = _MATH.sub(_math, text)
        text = _LITERAL_NEWLINE.sub("\n", text)
        if latex and re.search(r"\\[A-Za-z]{2,}|[\^_]\{|\\['`^\"~.=][A-Za-z{\\]|\\[cvuHrk]\{|\\[oOlLi]\b", text):
            text = latex_to_text(text)
    text = clean_characters(text)
    return "\n".join(line for line in (" ".join(x.split()) for x in text.split("\n")) if line)


# Structured-abstract headings that bioRxiv/medRxiv deliver glued to the text ("BackgroundHydroxychloroquine is…")
_SECTION_GLUE = re.compile(
    r"\b(Background|Objectives?|Aims?|Purpose|Importance|Introduction|Methods?|Design|Setting|"
    r"Participants|Interventions|Main outcome measures|Data sources|Study selection|Results|"
    r"Findings|Conclusions?|Interpretation|Significance|Funding)(?=[A-Z][a-z])"
)


def readable(text) -> str:
    """A stored title or abstract as shown on the page (still to be HTML-escaped)."""
    return _SECTION_GLUE.sub(r"\1: ", clean(text))


def element_text(node) -> str:
    """Text of an XML element with inline markup, exponents and formulas (PubMed titles and abstracts)."""
    parts = []

    def walk(el):
        tag = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        if tag in ("annotation", "annotation-xml"):          # a second copy of the formula
            pass
        elif tag in ("sup", "msup") and tag == "sup":
            parts.append(_superscript("".join(parts)[-20:], "".join(el.itertext())))
        else:
            parts.append(el.text or "")
            for k, child in enumerate(el):
                if tag == "msup" and k == 1:
                    parts.append(_superscript("".join(parts)[-20:], "".join(child.itertext())))
                    parts.append((child.tail or "").strip())
                    continue
                if tag == "mfrac" and k == 1:
                    parts.append("/")
                walk(child)
                parts.append(child.tail or "")

    walk(node)
    return clean("".join(parts)).replace("\n", " ")
