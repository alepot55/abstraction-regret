#!/usr/bin/env python3
"""Draw the three figures of README.md, light and dark, for a wide and for a narrow column.

Run:    python .github/readme/draw.py FONTS     (the app/fonts folder of github.com/alepot55/alepot55)
Needs:  pip install -e . fonttools brotli

A README cannot load a font, so the text is set as outlines. The ratios of `control` come from
paper/data/cross_arch/dfa_latch_a100.csv, the ones of `languages` from table 2 of the paper, and
`automaton` is what the package does on the text below.
"""

import csv
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from gpufsm import ANY_SYMBOL, NFABuilder, simulate

HERE = Path(__file__).resolve().parent
LATCH = HERE.parents[1] / "paper/data/cross_arch/dfa_latch_a100.csv"
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", grey="#a3a3a3", field="#ededed", out="#00854a"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", grey="#6e7681", field="#21262d", out="#2ea56a"),
}


class Face:
    """One cut of a variable font. Each glyph is defined once in a file, then used."""

    def __init__(self, file, **axes):
        self.id = f"{file[0]}{axes['wght']}-"
        font = instantiateVariableFont(TTFont(Path(sys.argv[1]) / file), axes)
        self.cmap, self.glyphs, self.upm = font.getBestCmap(), font.getGlyphSet(), font["head"].unitsPerEm

    def __call__(self, s, x, y, size, fill, anchor=0.0):
        """`s` at x, y: anchor 0 starts there, 0.5 is centred, 1 ends there"""
        k, at, out = size / self.upm, 0, ""
        for ch in s:
            glyph, name = self.glyphs[self.cmap[ord(ch)]], f"{self.id}{ord(ch)}"
            if ch != " ":
                pen = SVGPathPen(self.glyphs, ntos=lambda v: str(round(v)))
                glyph.draw(pen)
                Face.defs[name] = f'<path id="{name}" d="{pen.getCommands()}"/>'
                out += f'<use href="#{name}" x="{at:.0f}"/>'
            at += glyph.width
        x -= anchor * k * at
        self.end = x + k * at
        return f'<g fill="{fill}" transform="matrix({k:.5f} 0 0 {-k:.5f} {x:.1f} {y:.1f})">{out}</g>'


def box(x, y, w, h, fill):
    return f'<path fill="{fill}" d="M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z"/>'


def units(x, y, unit, height, start, end, fill):
    """a bar from start to end, cut at every whole unit: one piece is the time of CUDA"""
    out, gap = "", 2.5
    for i in range(int(end) + 1):
        a, b = max(start, i), min(end, i + 1)
        if b > a:
            out += box(x + i * unit + (a - i) * (unit - gap), y, (b - a) * (unit - gap), height, fill)
    return out


def languages(c, narrow):
    rows = [("NVIDIA Warp", "a thread", 0.85, 0.9), ("CUDA", "a thread", 1, 1), ("Gluon", "a tile", 2.7, 2.7), ("Triton", "a tile", 6, 8)]
    w, y, body = (400 if narrow else 846), 0, ""
    for i, (name, code, lo, hi) in enumerate(rows):
        ratio = f"{lo} to {hi}" if hi > lo else f"{lo}"
        y += 14 * (i == 2)
        if narrow:
            body += BOLD(name, 0, y + 17, 18, c["ink"]) + SANS(f"code for {code}", BOLD.end + 7, y + 17, 18, c["mute"])
            body += BOLD(ratio, w, y + 17, 18, c["ink"], 1)
            x, y, unit = 0, y + 27, 50.3
        else:
            body += BOLD(name, 0, y + 29, 21, c["ink"]) + SANS(f"code for {code}", 0, y + 53, 18, c["mute"])
            x, unit = 196, 70
            body += BOLD(ratio, x + hi * unit + 10, y + 41, 21, c["ink"])
        side = unit - 2.5
        body += units(x, y, unit, side, 0, lo, c["ink"]) + units(x, y, unit, side, lo, hi, c["grey"])
        y += side + 18
    return w, y - 18, body


def control(c, narrow):
    rows = list(csv.DictReader(LATCH.open()))
    panels = [
        ("latching", "Texts that match early", "Triton reads 1,024 bytes, the others about 50"),
        ("non-latching", "Texts that never match", "All three read the same 1,024 bytes"),
    ]
    body, y0 = "", 0
    for i, (regime, title, note) in enumerate(panels):
        x0, y = (0, y0) if narrow else (446 * i, 0)
        body += BOLD(title, x0, y + 17, 18, c["ink"]) + SANS(note, x0, y + 40, 17, c["mute"])
        y += 58
        speed = {(r["table_mb"], r["backend"]): float(r["throughput_gbps"]) for r in rows if r["regime"] == regime}
        for mb in ("1.0", "4.0", "16.0", "64.0"):
            body += SANS(f"{float(mb):.0f} MB", x0, y + 25, 17, c["mute"])
            for name, fill in (("Triton", c["ink"]), ("Warp", c["grey"])):
                ratio = speed[mb, "cuda"] / speed[mb, name.lower()]
                body += units(x0 + 60, y, 64, 17, 0, ratio, fill)
                body += SANS(f"{name} {ratio:.2f}", x0 + 60 + ratio * 64 + 6, y + 14.5, 17, c["ink"])
                y += 20
            y += 11
        y0 = y + 20
    return (400 if narrow else 846), y0 - 31, body


def automaton(c, narrow):
    words, text = ["cat", "cart", "art"], "a car at the arc, a cart"
    b = NFABuilder()
    start = b.add_state()
    b.set_start(start)
    b.add_transition(start, ANY_SYMBOL, start)
    states = []
    for word in words:
        last = start
        for i, letter in enumerate(word):
            state = b.add_state(accept=i == len(word) - 1)
            b.add_transition(last, letter, state)
            states.append((state, letter, i == len(word) - 1))
            last = state
    nfa = b.build()
    active, history = {start}, []
    for byte in text.encode():
        edges = [k for s in active for k in range(nfa.sym_row_ptr[s], nfa.sym_row_ptr[s + 1])]
        active = {int(nfa.sym_targets[k]) for k in edges if nfa.sym_symbols[k] in (byte, ANY_SYMBOL)}
        history.append(active)
    first = next(t for t, now in enumerate(history) if any(nfa.accept[s] for s in now))
    result = simulate(nfa, text.encode())
    assert tuple(map(int, result[:2])) == (1, first + 1) and first + 1 == len(text)

    w, left, h, size = (400, 16, 14, 17) if narrow else (846, 30, 24, 19)
    step = (w - left) / len(text)
    body = "".join(MONO(ch, left + (t + 0.5) * step, size, size, c["ink"], 0.5) for t, ch in enumerate(text) if ch != " ")
    y = size + 10
    for state, letter, end in states:
        body += MONO(letter, 0, y + h / 2 + size * 0.28, size, c["mute"])
        for t, now in enumerate(history):
            body += box(left + t * step + 1, y, step - 2, h, c["field"] if state not in now else c["out"] if end else c["ink"])
        y += h + (12 if end else 2)
    return w, y - 12, body


if __name__ == "__main__":
    SANS = Face("Archivo-Variable.woff2", wght=500, wdth=88)
    BOLD = Face("Archivo-Variable.woff2", wght=600, wdth=88)
    MONO = Face("ChivoMono-Variable.woff2", wght=430)
    for figure in (languages, control, automaton):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                Face.defs = {}
                w, h, body = figure(colours, size == "narrow")
                h = round(h + 1)
                # an app that ignores <picture> shows the light file, also on a dark page
                paper = box(0, 0, w, h, "#ffffff") if theme == "light" else ""
                head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
                (HERE / f"{figure.__name__}-{size}-{theme}.svg").write_text(f"{head}<defs>{''.join(Face.defs.values())}</defs>{paper}{body}</svg>\n")
