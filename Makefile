.PHONY: audit install lint format typecheck security test test-changed api-snapshot coverage stress llms-full check-models update-llamacpp all clean docs docs-imports docs-serve llms-sync llms-check conformance-sync conformance-check deploy deploy-status release

install:
	uv sync --extra dev

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

typecheck:
	uv run ty check src/roomkit/
	uv run pytest -m typing -q tests/test_typing_subclasses.py tests/test_typing_lazy_exports.py

security:
	uv run bandit -r src/ -c pyproject.toml

# Same two passes CI runs, so a new advisory can be seen before pushing:
# the core gates, the extras only report.
#
# --python pins the interpreter pip-audit resolves against: 3.12, this project's
# floor and what CI installs. Without it uvx may pick an older one, and the pass
# then dies on "no matching distribution" for any dependency requiring >=3.12 —
# a resolution failure that reads exactly like a clean run in the extras pass,
# since that one only reports.
#
# The requirement files go to a directory of their own under $TMPDIR, removed
# on exit, so two runs never share one and nothing is left in /tmp.
audit:
	tmp=$$(mktemp -d) && trap 'rm -rf "$$tmp"' EXIT && \
	uv export --frozen --no-dev --no-emit-project --format requirements-txt -o "$$tmp/core.txt" && \
	uvx --python 3.12 pip-audit --requirement "$$tmp/core.txt" && \
	{ uv export --frozen --no-dev --no-emit-project --extra all --no-hashes --format requirements-txt -o "$$tmp/all.txt" && \
	  uvx --python 3.12 pip-audit --requirement "$$tmp/all.txt" || \
	  echo "audit: the extras pass failed or found advisories (reported, not gating)"; }

# One worker per core (pytest-xdist); an idle worker takes tests queued for a
# busy one, since a few tests wait seconds in real time (20% sooner than an
# even split). Not in addopts: a bare pytest, as the smoke job runs, lacks it.
PARALLEL = -n auto --dist worksteal

# The whole suite.
test:
	uv run pytest $(PARALLEL)

# Only the tests whose code changed since the last run (pytest-testmon; the
# first run records, and runs everything). A dependency testmon cannot see —
# a data file, a module installed into sys.modules — needs `make test`, which
# `make all` and CI run.
test-changed:
	uv run pytest $(PARALLEL) --testmon --testmon-forceselect

# Rewrite tests/public_api_signatures.json and tests/public_api_names.json
# from the code. The files are the exact public surface, which roomkit-rs
# pins: a public name, member or parameter added, changed or dropped fails
# test_public_api.py until this runs. The commit that changes the surface
# runs it; one that breaks a caller on purpose also carries its BREAKING entry.
# It runs in an environment of its own installed with --extra all and
# --extra dev (made on first use), so every name the dev environment resolves
# is pinned, and so is one only an extra of `all` resolves, roomkit.webrtc's;
# extras outside both (webtransport, the local model runtimes neutts, qwen-*,
# pocket-tts, phonon, vui...) are not.
# The dev environment's guard leaves out what its missing extras resolve.
API_SNAPSHOT_ENV ?= .venv-api-snapshot
api-snapshot:
	UV_PROJECT_ENVIRONMENT=$(API_SNAPSHOT_ENV) uv run --frozen --extra all --extra dev python -m tests.api_signatures

coverage:
	uv run pytest $(PARALLEL) --cov=roomkit --cov-report=term-missing

stress:
	uv run pytest -m stress -v

llms-full:
	uv run python scripts/build_llms_full.py

# Check provider catalogs and GitHub release assets for local models.
# `make release` runs this before changing the version.
check-models:
	uv run python scripts/check_models.py

# Pin llama.cpp's latest stable release for the llamacpp provider (archives and
# SHA-256 from the GitHub release). Pass a tag to pin another: BUILD=v0.8.0 (a
# stable release) or BUILD=b11960 (a nightly build).
update-llamacpp:
	uv run python scripts/update_llamacpp_build.py $(BUILD)
	uv run ruff format src/roomkit/providers/llamacpp/_builds.py

all: conformance-check lint typecheck security test

clean:
	rm -rf dist/ build/ .pytest_cache/ .ruff_cache/ htmlcov/ .coverage .testmondata*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true

# --- Documentation ---

DOCS_DIR ?= ../roomkit-docs

docs: llms-check docs-imports
	uv run --extra docs mkdocs build --strict -f $(DOCS_DIR)/mkdocs.yml

# The docs site's pages import roomkit names from public paths only, as
# tests/test_public_imports.py checks roomkit's own examples and documents.
docs-imports:
	uv run python -m tests.public_imports $(DOCS_DIR)/docs

docs-serve:
	uv run --extra docs mkdocs serve -f $(DOCS_DIR)/mkdocs.yml

# llms.txt and llms-full.txt are written here (llms-full.txt from docs/c7); the
# docs site serves copies of them. Never edit the copies in roomkit-docs.
llms-sync: llms-full
	cp llms.txt llms-full.txt $(DOCS_DIR)/docs/

llms-check:
	@cmp -s llms.txt $(DOCS_DIR)/docs/llms.txt && cmp -s llms-full.txt $(DOCS_DIR)/docs/llms-full.txt \
		|| { echo "$(DOCS_DIR)/docs/llms*.txt differ from roomkit's: run 'make llms-sync' and commit the copies"; exit 1; }

# The shared conformance suite (roomkit-specs conformance/): its scenarios at
# one commit of roomkit-specs' origin/main, copied into tests/conformance/scenarios
# with that commit recorded in tests/conformance/SPECS_COMMIT and the copy's
# fingerprint in tests/conformance/SCENARIOS_SHA256, which the suite checks.
# The copy is never edited here: change the scenarios in roomkit-specs, push
# them, fetch, and sync again. SPECS_DIR is the roomkit-specs checkout beside
# this repository's main one, a worktree's included; SPECS_REF names the
# commit. ALLOW_UNPUSHED=1 takes a commit origin/main does not hold yet, for a
# copy synced again before it is pushed.
SPECS_DIR ?= $(abspath $(dir $(shell git rev-parse --path-format=absolute --git-common-dir))../roomkit-specs)
SPECS_REF ?= origin/main

conformance-sync:
	@commit=$$(git -C "$(SPECS_DIR)" rev-parse --verify "$(SPECS_REF)^{commit}") && \
	if ! git -C "$(SPECS_DIR)" merge-base --is-ancestor "$$commit" origin/main; then \
		if [ "$(ALLOW_UNPUSHED)" = 1 ]; then \
			echo "warning: roomkit-specs $$commit is not on origin/main: sync again once it is"; \
		else \
			echo "roomkit-specs $$commit is not on origin/main: push it and fetch first"; exit 1; \
		fi; \
	fi && \
	rm -rf tests/conformance/scenarios && mkdir -p tests/conformance && \
	git -C "$(SPECS_DIR)" archive --format=tar "$$commit" conformance/scenarios \
		| tar -x --strip-components=1 -C tests/conformance && \
	echo "$$commit" > tests/conformance/SPECS_COMMIT && \
	(cd tests/conformance && find scenarios -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64) \
		> tests/conformance/SCENARIOS_SHA256 && \
	echo "tests/conformance synced from roomkit-specs $$commit"

# A local gate, which `make all` runs first: the copy's roomkit-specs commit is
# on roomkit-specs' origin/main, so a copy synced from a commit not pushed yet
# is never pushed itself. Skipped without a roomkit-specs checkout, as in CI;
# ALLOW_UNPUSHED=1 only warns, for local work.
conformance-check:
	@commit=$$(cat tests/conformance/SPECS_COMMIT) && \
	if ! git -C "$(SPECS_DIR)" rev-parse --git-dir >/dev/null 2>&1; then \
		echo "conformance-check: no roomkit-specs checkout at $(SPECS_DIR), skipped"; \
	elif git -C "$(SPECS_DIR)" merge-base --is-ancestor "$$commit" origin/main 2>/dev/null; then \
		echo "conformance-check: roomkit-specs $$commit is on origin/main"; \
	elif [ "$(ALLOW_UNPUSHED)" = 1 ]; then \
		echo "warning: roomkit-specs $$commit is not on origin/main: sync again once it is"; \
	else \
		echo "conformance-check: roomkit-specs $$commit is not on origin/main: push it, fetch, and run make conformance-sync"; \
		exit 1; \
	fi

# --- Website deployment ---

deploy:
	./deploy.sh full

deploy-status:
	./deploy.sh status

# --- Release (bump, test, build, publish, tag, push) ---

release:
ifndef VERSION
	$(error VERSION is required. Usage: make release VERSION=0.4.1)
endif
	./scripts/release.sh $(VERSION)
