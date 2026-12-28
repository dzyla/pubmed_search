"""Readable titles and abstracts (textclean.py)."""
import pytest

from textclean import readable


@pytest.mark.parametrize("raw, shown", [
    (r"$\alpha_{1}\leq 10^{-3}$", "α1 ≤ 10⁻³"),
    (r"$\mathcal{N}=4$ SYM on $S^{3}$", "N=4 SYM on S³"),
    (r"at $\sqrt{s_{NN}}$ = 200 GeV, $\frac{a}{b}$", "at √(sNN) = 200 GeV, a/b"),
    (r"polarized ${}^3\mathrm{He}$ at 20$^{\circ}$C", "polarized ³He at 20°C"),
    (r"M\'{e}zard and Schr\"odinger, Ka\v{c}anov", "Mézard and Schrödinger, Kačanov"),
    (r"\textit{E. coli} \emph{in vivo}~\cite{abc} 5\%", "E. coli in vivo 5%"),
    (r"codes in $K_m \times P_n$ and $% Q_{3}^{2}\subset E$", "codes in Km × Pn and Q3² ⊂ E"),
    (r"B\.ilal Tekyolda\c{s}", "Bilal Tekyoldaş"),
    ("costs $250 for a and $312 billion", "costs $250 for a and $312 billion"),
    ("US$3.5 to US$4", "US$3.5 to US$4"),
    (r"\nResultsThe score was &le; 5", "Results: The score was ≤ 5"),
    ("p <0.05 and age >65", "p <0.05 and age >65"),
    ("10<sup>-3</sup> M CO<sub>2</sub>, Ca<sup>2+</sup>", "10⁻³ M CO2, Ca2+"),
    ("&amp;lt;b&amp;gt;Aim:&amp;lt;/b&amp;gt; x", "Aim: x"),
    ("zero\u200bwidth\u2009space\xad", "zerowidth space"),
    ("BackgroundHydroxychloroquine is", "Background: Hydroxychloroquine is"),
    (None, ""), (float("nan"), ""),
])
def test_readable(raw, shown):
    assert readable(raw) == shown


def test_page_escapes_what_the_cleaner_unescapes():
    from ui_components import _e
    assert "<script" not in _e(readable("&lt;script&gt;alert(1)&lt;/script&gt;"))
