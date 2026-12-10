"""Builds report/final/main.tex from build/main_src.tex: runs BibTeX once against report/refs.bib and inlines the
resulting .bbl, so main.tex needs no .bib or .bst. Usage: python3 make_main.py"""
import os, shutil, subprocess, tempfile
B = os.path.dirname(os.path.abspath(__file__)); F = os.path.dirname(B); R = os.path.dirname(F)
src = open(os.path.join(B, "main_src.tex")).read()
with tempfile.TemporaryDirectory() as t:
    for f in ("refs.bib", "ACM-Reference-Format.bst", "acmart.cls"):
        shutil.copy(os.path.join(R, f), t)
    shutil.copytree(os.path.join(F, "figures"), os.path.join(t, "figures"))
    open(os.path.join(t, "main.tex"), "w").write(src)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=t, capture_output=True)
    subprocess.run(["bibtex", "main"], cwd=t, check=True, capture_output=True)
    bbl = open(os.path.join(t, "main.bbl")).read()
out = src.replace("\\bibliographystyle{ACM-Reference-Format}\n\\bibliography{refs}\n",
                  "% Bibliography inlined from refs.bib with ACM-Reference-Format.bst (build/make_main.py).\n" + bbl)
assert out != src
open(os.path.join(F, "main.tex"), "w").write(out)
print("wrote", os.path.join(F, "main.tex"))
