.PHONY: smoke test

PYTHON ?= python

smoke:
	$(PYTHON) -m utils.smoke_test

test:
	$(PYTHON) -m unittest -v utils.test_reordering
