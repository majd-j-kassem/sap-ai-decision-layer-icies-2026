PY = ../clean_pipeline/.venv/bin/python
.PHONY: paper assets clean
paper: assets
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main || true
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
assets:
	cd ../clean_pipeline && .venv/bin/python ../paper/compute_t2b_value.py
	cd ../clean_pipeline && .venv/bin/python ../paper/compute_t_sens.py
	$(PY) gen_tables.py
	$(PY) make_figures.py
clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf
