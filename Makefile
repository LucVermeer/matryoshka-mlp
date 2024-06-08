.PHONY: help reorder eval smoke

PYTHON ?= python
WEIGHTS ?= weights/vit_b_16_mat.pth

help:
	@echo "Common targets:"
	@echo "  make reorder      # reorder neurons with activation magnitude"
	@echo "  make eval         # evaluate reordered weights"
	@echo "  make smoke        # run synthetic smoke test (no ImageNet needed)"

reorder:
	$(PYTHON) -m utils.weight_reorder --loss-type mag --weights $(WEIGHTS)

eval:
	$(PYTHON) -m utils.eval --loss-type mag

smoke:
	$(PYTHON) -m utils.smoke_test --weights $(WEIGHTS)
