"""
Reads the hard facts in a structure question: "mouse antibody bound to HIV envelope",
"human mediator complex better than 3.5 Å", "E. coli pilus structure high res".

Embeddings find the topic but blur species and numbers. A resolution given as a number
filters; everything else (organism, antibody host, method, "high resolution") only moves
matching studies up, so a misread word never hides a result.
"""
import re
from typing import NamedTuple, Optional

HIGH_RESOLUTION = 3.0            # Å, for "high resolution" without a number
MAX_CHARS = 400                  # longer text is a pasted abstract, not a question
# everyday name -> (label, pattern of the scientific name at the start of the organism)
SPECIES = [
    (r"humans?|homo sapiens", "human", "Homo sapiens"),
    (r"mouse|mice|murine|mus musculus", "mouse", "Mus musculus"),
    (r"rats?|rattus norvegicus", "rat", "Rattus"),
    (r"rabbits?", "rabbit", "Oryctolagus"),
    (r"llamas?|lama glama", "llama", "Lama glama"),
    (r"alpacas?", "alpaca", "Vicugna"),
    (r"camels?|dromedary", "camel", "Camelus"),
    (r"camelids?", "camelid", "Lama|Vicugna|Camelus"),
    (r"rhesus(?: macaques?)?|macaques?|monkeys?", "macaque", "Macaca|Chlorocebus"),
    (r"bovine|cows?|cattle", "bovine", "Bos "),
    (r"pigs?|porcine", "pig", "Sus scrofa"),
    (r"sheep|ovine", "sheep", "Ovis"),
    (r"chickens?", "chicken", "Gallus"),
    (r"zebrafish", "zebrafish", "Danio"),
    (r"frogs?|xenopus", "Xenopus", "Xenopus"),
    (r"fruit fly|fruit flies|drosophila", "Drosophila", "Drosophila"),
    (r"arabidopsis", "Arabidopsis", "Arabidopsis"),
    (r"(?:budding |baker'?s )?yeast", "yeast", "Saccharomyces|Komagataella|Schizosaccharomyces"),
    (r"fission yeast", "fission yeast", "Schizosaccharomyces"),
    (r"e\.? ?coli|escherichia coli", "E. coli", "Escherichia coli"),
    (r"m\.? ?tuberculosis|mycobacterium tuberculosis|mtb", "M. tuberculosis", "Mycobacterium tuberculosis"),
    (r"s\.? ?aureus|staphylococcus aureus", "S. aureus", "Staphylococcus aureus"),
    (r"p\.? ?aeruginosa|pseudomonas aeruginosa", "P. aeruginosa", "Pseudomonas aeruginosa"),
    (r"b\.? ?subtilis|bacillus subtilis", "B. subtilis", "Bacillus subtilis"),
    (r"c\.? ?elegans|caenorhabditis elegans", "C. elegans", "Caenorhabditis elegans"),
    (r"p\.? ?falciparum|plasmodium falciparum", "P. falciparum", "Plasmodium falciparum"),
    (r"s\.? ?cerevisiae|saccharomyces cerevisiae", "S. cerevisiae", "Saccharomyces cerevisiae"),
]
PATTERN_OF = {label: pattern for _, label, pattern in SPECIES}
_ANTIBODY = r"(?:antibod(?:y|ies)|nanobod(?:y|ies)|fabs?|mabs?|scfvs?|vhhs?|sybod(?:y|ies)|immunoglobulins?|iggs?)"
# "mouse antibody", "mouse neutralizing monoclonal antibodies", "antibody from mouse"
_HOST_BEFORE = r"\b(?:{0})(?:[ -](?!(?:and|or|with|bound|in|to|by|of|receptor|protein)\b)[\w-]+){{0,3}}[ -]" + _ANTIBODY + r"\b"
_HOST_AFTER = _ANTIBODY + r" (?:from|raised in|elicited in|isolated from) (?:an? |the )?(?:{0})\b"
# "human immunodeficiency virus", "mouse hepatitis virus": the name of a virus, not of a host
_VIRUS = r"\b(?:{0})(?:[ -][\w-]+){{0,3}}[ -]?\w*virus(?:es)?\b"
_NUMBER = r"(\d{1,2}(?:\.\d{1,2})?)\s*-?\s*(?:å|angstroms?|ångströms?|a(?= |$|[.,;?)]))"
_RESOLUTION = re.compile(
    r"(?:\b(?:at|under|below|up to|better than|less than|higher than|finer than|resolution)\b|[<≤~@]=?)\s*"
    r"(?:(?:a |an |about |around |least |resolution |of |better |than |below |under |[<≤~]=?)\s*)*" + _NUMBER +
    r"(?:\s*(?:resolution|or better|or higher|or less))*|" + _NUMBER + r"\s*(?:resolution|or better|or less)", re.I)
_HIGH = re.compile(r"\b(?:high|best|good|near[- ]?atomic|atomic)[- ]?res(?:olution)?\b\.?", re.I)
_METHODS = [(r"cryo-? ?em|cryo-?electron microscopy|electron cryo-?microscopy|single[- ]particle", "Cryo-EM"),
            (r"x-? ?ray|crystal structures?|crystallograph\w+|co-?crystal\w*", "X-ray"),
            (r"nmr|solution structures?", "NMR")]


class Facts(NamedTuple):
    max_resolution: Optional[float] = None      # filter
    high_resolution: bool = False               # the rest are preferences
    method: Optional[str] = None
    organisms: tuple = ()                       # labels of SPECIES
    antibody_hosts: tuple = ()
    text: str = ""                              # the question without the resolution

    @property
    def preferences(self) -> tuple:
        """Hashable [(kind, value)] for search_logic."""
        return (tuple(("organism", o) for o in self.organisms) + tuple(("antibody", o) for o in self.antibody_hosts)
                + ((("method", self.method),) if self.method else ())
                + ((("resolution", HIGH_RESOLUTION),) if self.high_resolution else ()))

    def describe(self) -> list:
        """What was understood, for the reader."""
        out = [f"{self.max_resolution:g} Å or better"] if self.max_resolution else []
        out += [f"{h} antibodies first" for h in self.antibody_hosts] + [f"{o} proteins first" for o in self.organisms]
        if self.high_resolution:
            out.append(f"{HIGH_RESOLUTION:g} Å or better first")
        return out + ([f"{self.method} first"] if self.method else [])


def parse(question: str) -> Facts:
    q = re.sub(r"\s+", " ", str(question or "")).strip()
    if not q or len(q) > MAX_CHARS:
        return Facts(text=q)
    resolution, text = None, q
    m = _RESOLUTION.search(q)
    if m:
        value = float(m.group(1) or m.group(2))
        if 0.5 <= value <= 50:
            resolution, text = value, q[:m.start()] + " " + q[m.end():]
    high = resolution is None and _HIGH.search(q) is not None
    text = re.sub(r"\s+", " ", _HIGH.sub(" ", text)).strip(" ,.;") or q
    hosts, organisms = [], []
    for names, label, _ in SPECIES:
        if re.search(_HOST_BEFORE.format(names), q, re.I) or re.search(_HOST_AFTER.format(names), q, re.I):
            hosts.append(label)
        rest = q
        for pattern in (_HOST_BEFORE, _HOST_AFTER, _VIRUS):
            rest = re.sub(pattern.format(names), " ", rest, flags=re.I)
        if re.search(rf"\b(?:{names})\b", rest, re.I):
            organisms.append(label)
    if "fission yeast" in organisms:
        organisms.remove("yeast")
    method = next((m for p, m in _METHODS if re.search(rf"\b(?:{p})\b", q, re.I)), None)
    return Facts(resolution, high, method, tuple(organisms), tuple(hosts), text)
