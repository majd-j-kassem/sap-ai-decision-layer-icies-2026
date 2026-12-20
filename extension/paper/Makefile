PY = ../clean_pipeline/.venv/bin/python
.PHONY: paper assets clean supplement
paper: assets
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main || true
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
assets:
	cd ../clean_pipeline && .venv/bin/python ../paper/compute_t2b_value.py
	cd ../clean_pipeline && .venv/bin/python ../paper/compute_t_sens.py
	$(PY) gen_tables.py
	mkdir -p tables/olist && cp ../clean_pipeline_olist/tables/*.tex tables/olist/
	$(PY) make_figures.py
	$(PY) gen_tables_final.py
supplement:
	pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
	pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf
