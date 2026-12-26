# make          the paper (main.pdf)
# make figures  redraw every figure; most need the raw telemetry (scripts/fields.py fetch)
PYTHON ?= python

main.pdf: main.tex macros.tex refs.bib $(wildcard sections/*.tex) $(wildcard figures/pdf/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	for f in figures/fig_*.py; do $(PYTHON) $$f || exit 1; done

clean:
	latexmk -C

.PHONY: figures clean
