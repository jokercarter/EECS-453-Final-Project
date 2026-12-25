"""Checks on the manuscript: open placeholders, citations, unused references, numbers.tex up to date, abstract length.

  python scripts/check.py            (placeholders are reported)
  python scripts/check.py --final    (placeholders are errors)
"""
import glob, os, re, subprocess, sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
src = {f: open(f, encoding="utf-8").read() for f in ["main.tex", *sorted(glob.glob("sections/*.tex"))]}
bib = set(re.findall(r"^@\w+\{([^,]+),", open("refs.bib", encoding="utf-8").read(), re.M))
errors, body = [], "\n".join(src.values())
cited = {k.strip() for m in re.findall(r"\\cite[tp]?\*?(?:\[[^]]*\])*\{([^}]+)\}", body) for k in m.split(",")}
errors += [f"cited but not in refs.bib: {k}" for k in sorted(cited - bib)]
print("in refs.bib but not cited:", ", ".join(sorted(bib - cited)) or "none")

old = open("numbers.tex", encoding="utf-8").read()
subprocess.run([sys.executable, "scripts/make_numbers.py"], check=True, stdout=subprocess.DEVNULL)
if open("numbers.tex", encoding="utf-8").read() != old:
    errors.append("numbers.tex was out of date (now regenerated)")

n = 0
for f, t in src.items():
    for i, line in enumerate(t.split("\n"), 1):
        if r"\pending{" in line and r"\newcommand" not in line:
            n += 1
            print(f"placeholder {f}:{i}: {line[line.index(chr(92) + 'pending{') + 9:][:90]}")
if n and "--final" in sys.argv:
    errors.append(f"{n} placeholders left")

macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", old))
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src["main.tex"], re.S)[1]
abstract = re.sub(r"\\(\w+)", lambda m: macros.get(m[1], m[0]), abstract)
size = len(" ".join(abstract.split()))
print(f"abstract: about {size} characters (arXiv limit 1920)")
if size > 1920:
    errors.append("abstract too long for arXiv")
print("\n".join("ERROR " + e for e in errors) or "no errors")
sys.exit(bool(errors))
