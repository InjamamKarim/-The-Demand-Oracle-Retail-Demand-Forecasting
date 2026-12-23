PYTHON ?= /opt/homebrew/Caskroom/miniforge/base/bin/python
MPLCONFIGDIR ?= /tmp/matplotlib

.PHONY: all pipeline test notebook clean

all: test pipeline notebook

pipeline:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) -u -m src.run_pipeline

test:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) -m unittest discover -s tests -v

notebook:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) scripts/build_notebook.py
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/estimation_and_diagnostics.ipynb

clean:
	rm -rf artifacts/data/*.parquet artifacts/tables/* reports/figures/*.png reports/*.pdf dashboard/*.html
