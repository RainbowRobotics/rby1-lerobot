# Run inside the Python environment to use, e.g. after `conda activate lerobot`.
PYTHON ?= python
ENV_TOOL = $(PYTHON) tools/rby1_env.py

.PHONY: help install doctor test

help:
	@echo "make install [WITH=spacemouse] [DRY_RUN=1]  install or update everything in the active environment"
	@echo "make doctor                                 show what is installed and what does not fit"
	@echo "make test                                   hardware-free tests (needs pytest)"
	@echo "make dev-<component>                        editable copy in third_party/, to develop it"
	@echo "make bump-<component> REF=<commit or tag>   change the pinned commit in components.toml"

install:
	@$(ENV_TOOL) install $(foreach c,$(WITH),--with $(c)) $(if $(DRY_RUN),--dry-run) $(if $(FORCE),--force)

doctor:
	@$(ENV_TOOL) doctor

test:
	$(PYTHON) -m pytest -q tests lerobot-client-zmq/tests

dev-%:
	@$(ENV_TOOL) dev $*

bump-%:
	@$(ENV_TOOL) bump $* "$(REF)"
