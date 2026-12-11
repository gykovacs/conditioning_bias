# The pipeline of the paper. Run from this directory:  make help
#
#   make smoke        a few minutes: every stage on a tiny configuration, twice, with a check
#                     that both passes give identical results
#   make all          the full study: experiments, analysis, tables, figures and numbers
#
# The experiment targets are resumable: finished units of work are not recomputed unless the
# code or the configuration they depend on changed.

PYTHON  ?= python
JOBS    ?=
RESULTS ?= ../results
PAPER   ?= ../results/paper

JOBS_ARG = $(if $(JOBS),--jobs $(JOBS),)

.PHONY: help all real large excluded boosting synthetic robustness curvature selectability \
        retrain brier-depth alternatives timing experiments analyze paper smoke test clean-smoke check-env

help:
	@sed -n '1,9p' Makefile
	@echo "Targets: real large excluded boosting synthetic robustness curvature selectability retrain brier-depth alternatives timing | experiments | analyze | paper | all | smoke | test"
	@echo "Variables: PYTHON=$(PYTHON) JOBS=$(JOBS) RESULTS=$(RESULTS) PAPER=$(PAPER)"

# the package must be imported from this repository, not from another installed copy
check-env:
	@$(PYTHON) -c "import os, conditioning_bias as c; p = os.path.realpath(c.__file__); \
	assert p.startswith(os.path.realpath('..') + os.sep), 'conditioning_bias is imported from ' + p"

real: check-env
	$(PYTHON) run_real.py main --pool main --results-dir $(RESULTS) $(JOBS_ARG)

large: check-env
	$(PYTHON) run_real.py main --pool large --results-dir $(RESULTS) $(JOBS_ARG)

excluded: check-env
	$(PYTHON) run_real.py main --pool excluded --results-dir $(RESULTS) $(JOBS_ARG)

boosting: check-env
	$(PYTHON) run_real.py boosting --results-dir $(RESULTS) $(JOBS_ARG)

synthetic: check-env
	$(PYTHON) run_synthetic.py --results-dir $(RESULTS) $(JOBS_ARG)

# E6: data-generating process variants and seed stakes (seed needs the E1 results)
robustness: check-env real
	$(PYTHON) run_robustness.py seed --results-dir $(RESULTS) $(JOBS_ARG)
	$(PYTHON) run_robustness.py synthetic --results-dir $(RESULTS) $(JOBS_ARG)

# E8: skew and curvature varied independently
curvature: check-env
	$(PYTHON) run_curvature.py --results-dir $(RESULTS) $(JOBS_ARG)

# E9: can the better operator be learned where one exists?
selectability: check-env
	$(PYTHON) run_selectability.py --results-dir $(RESULTS) $(JOBS_ARG)

# E10: does retraining on negated features reproduce the other operator?
retrain: check-env
	$(PYTHON) run_retrain.py --results-dir $(RESULTS) $(JOBS_ARG)

# E11: the population tail with the depth selected by the Brier score
brier-depth: check-env
	$(PYTHON) run_brier_depth.py --results-dir $(RESULTS) $(JOBS_ARG)

# E7: count-weighted routing on the E1 final models, and selection by the Brier score
alternatives: check-env real large
	$(PYTHON) run_alternatives.py weighted --results-dir $(RESULTS) $(JOBS_ARG)
	$(PYTHON) run_alternatives.py selection --results-dir $(RESULTS) $(JOBS_ARG)

# wall-clock timings: machine-dependent, so not part of experiments or smoke
timing: check-env
	$(PYTHON) timing.py --results-dir $(RESULTS)

experiments: real large excluded boosting synthetic robustness curvature selectability retrain brier-depth alternatives

analyze: check-env
	$(PYTHON) analyze.py --results-dir $(RESULTS)

paper: analyze
	$(PYTHON) make_tables.py --results-dir $(RESULTS) --paper-dir $(PAPER)
	$(PYTHON) make_figures.py --results-dir $(RESULTS) --paper-dir $(PAPER)

all: experiments paper

SMOKE = ../results-smoke
smoke: check-env clean-smoke
	for pass in a b; do \
	  $(PYTHON) run_real.py main --pool main --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_real.py main --pool large --smoke --datasets segment0,ccpp --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_real.py main --pool excluded --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_real.py boosting --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_synthetic.py --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_robustness.py seed --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_robustness.py synthetic --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_curvature.py --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_selectability.py --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_retrain.py --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_brier_depth.py --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_alternatives.py weighted --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) run_alternatives.py selection --smoke --results-dir $(SMOKE)/$$pass $(JOBS_ARG) && \
	  $(PYTHON) analyze.py --results-dir $(SMOKE)/$$pass && \
	  $(PYTHON) make_tables.py --results-dir $(SMOKE)/$$pass --paper-dir $(SMOKE)/$$pass/paper && \
	  $(PYTHON) make_figures.py --results-dir $(SMOKE)/$$pass --paper-dir $(SMOKE)/$$pass/paper || exit 1; \
	done
	diff -r $(SMOKE)/a/derived $(SMOKE)/b/derived
	diff -r $(SMOKE)/a/paper $(SMOKE)/b/paper
	@echo "smoke run passed: two passes gave identical results"

clean-smoke:
	rm -rf $(SMOKE)

test:
	cd .. && $(PYTHON) -m pytest tests -q
