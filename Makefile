PYTHON ?= python3
ZIP_FILE := dist/edgesim.zip
TINY_RESULTS := results/tiny_E1.jsonl

.PHONY: setup test test-py35 test-path-spaces zip sweep-local trace-fallback clean

setup:
	"$(PYTHON)" -m pip install -r "requirements-tierB.txt"

test:
	"$(PYTHON)" -m pytest -q "tests/tier_a" "tests/tier_b"

test-py35:
	"./scripts/check_py35.sh"

test-path-spaces:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	project="$$tmp/project with spaces"; mkdir -p "$$project"; \
	cp -R "Makefile" "edgesim" "traces" "analysis" "experiments" "spark_jobs" "tests" "$$project/"; \
	"$(MAKE)" -C "$$project" test zip sweep-local PYTHON="$(PYTHON)"

zip:
	mkdir -p "dist"
	rm -f "$(ZIP_FILE)"
	zip -q "$(ZIP_FILE)" "edgesim/"*.py

sweep-local:
	mkdir -p "results"
	"$(PYTHON)" -m edgesim.cli sweep --serial "experiments/tiny_E1.json" > "$(TINY_RESULTS)"

trace-fallback:
	"$(PYTHON)" -m traces.build_topology --source synthetic

clean:
	rm -f "$(ZIP_FILE)" "$(TINY_RESULTS)"

.PHONY: phase2 sweep-phase2 validate-optimal figs

phase2: sweep-phase2 validate-optimal
	"$(MAKE)" figs PYTHON="$(PYTHON)"

sweep-phase2:
	mkdir -p "results"
	"$(PYTHON)" -m edgesim.cli sweep --serial "experiments/E1.json" > "results/E1.jsonl"
	"$(PYTHON)" -m edgesim.cli sweep --serial "experiments/E2.json" > "results/E2.jsonl"

validate-optimal:
	"$(PYTHON)" -m analysis.validate_optimal

figs:
	"$(PYTHON)" -m analysis.make_fig1
	"$(PYTHON)" -m analysis.make_fig2
	"$(PYTHON)" -m analysis.make_fig3
	"$(PYTHON)" -m analysis.compare_paper

.PHONY: sweep-docker
sweep-docker:
	"./cluster/docker/submit.sh"

SF_RAW ?= data/raw/sf
.PHONY: traces-sf
traces-sf:
	@set -e; for edges in 8 16 32; do \
		"$(PYTHON)" -m traces.build_topology --source sf --raw-dir "$(SF_RAW)" \
			--edges "$$edges" --out "data/processed/sf_map_m$$edges"; \
	done

.PHONY: figs-phase4 demo

figs-phase4: figs
	"$(PYTHON)" -m analysis.make_fig4
	"$(PYTHON)" -m analysis.make_fig5
	"$(PYTHON)" -m analysis.make_fig6
	"$(PYTHON)" -m analysis.make_fig7
	"$(PYTHON)" -m analysis.make_fig8
	"$(PYTHON)" -m analysis.plot_e5_sigma

demo:
	"$(PYTHON)" -m analysis.animate
