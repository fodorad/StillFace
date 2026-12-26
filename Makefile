.PHONY: install dev upgrade fix lint type-check test docs docs-serve diagrams check clean help \
	audio-envs audio-smoke audio-contract \
	video-env video-contract video-run video-status video-pause video-resume \
	page-contract page-run

help:
	@echo "Setup:    install | dev | upgrade"
	@echo "Fix:      fix"
	@echo "Checks:   lint | type-check | test | docs | check"
	@echo "Docs:     docs-serve | diagrams"
	@echo "Audio:    audio-envs | audio-smoke | audio-contract  (need STILLFACE_AUDIO_ENVS)"
	@echo "Video:    video-env | video-contract | video-run LEVEL=2hz | video-status | video-pause | video-resume"
	@echo "PaGE:     page-contract | page-run SESSIONS=list.txt  (SLURM, see envs/page/README.md)"
	@echo "Cleanup:  clean"

# ── Audio model environments (local only, not in CI) ───────────────────────────
# One uv project per model group in envs/audio/; the environments are created below
# $STILLFACE_AUDIO_ENVS, outside the repository.

AUDIO_ENVS := $(notdir $(patsubst %/,%,$(dir $(wildcard envs/audio/*/pyproject.toml))))
AUDIO_PIXI_ENVS := $(notdir $(patsubst %/,%,$(dir $(wildcard envs/audio/*/pixi.toml))))

audio-envs:
	@test -n "$(STILLFACE_AUDIO_ENVS)" || (echo "Set STILLFACE_AUDIO_ENVS first" && exit 1)
	@for name in $(AUDIO_ENVS); do \
		echo "== $$name"; \
		UV_PROJECT_ENVIRONMENT="$(STILLFACE_AUDIO_ENVS)/$$name" \
			uv sync --frozen --project "envs/audio/$$name" || exit 1; \
	done
	@for name in $(AUDIO_PIXI_ENVS); do \
		echo "== $$name (pixi)"; \
		pixi install --manifest-path "envs/audio/$$name/pixi.toml" || exit 1; \
		ln -sfn "$(CURDIR)/envs/audio/$$name/.pixi/envs/default" "$(STILLFACE_AUDIO_ENVS)/$$name"; \
	done

audio-smoke:
	uv run python -m stillface.features.audio.smoke

# Every model in its real environment against its output contract; set
# STILLFACE_AUDIO_TEST_WAV to a real 16 kHz mono recording for meaningful segments.
audio-contract:
	@test -n "$(STILLFACE_AUDIO_ENVS)" || (echo "Set STILLFACE_AUDIO_ENVS first" && exit 1)
	uv run python -m unittest -v tests.features.audio.test_model_contract

# ── Video model environment and run (local only, not in CI) ────────────────────
# One uv project (envs/video) whose environment lives outside the repository. The run is
# detached and resumable: stop it with video-pause (or kill it), start it again any time.

STILLFACE_VIDEO_ENV ?= $(HOME)/.cache/stillface/envs/video
VIDEO_PY := $(STILLFACE_VIDEO_ENV)/bin/python
LEVEL ?= 2hz
VIDEO_LOGS := data/DB_PROCESSED/ELTE-PPK_StillFace/video/logs

video-env:
	UV_PROJECT_ENVIRONMENT="$(STILLFACE_VIDEO_ENV)" uv sync --project envs/video
	@if [ -n "$(EXORDIUM_DIR)" ]; then \
		uv pip install --python "$(VIDEO_PY)" -e "$(EXORDIUM_DIR)[video]"; \
	fi

video-contract:
	$(VIDEO_PY) -m unittest -v tests.features.video.test_model_contract

# Fully detached (own session via POSIX setsid): survives the terminal or agent session ending.
# The supervisor restarts the resumable run after a crash until every session is done.
video-run:
	@mkdir -p $(VIDEO_LOGS)
	perl -MPOSIX -e 'POSIX::setsid() or die; open STDIN, "<", "/dev/null"; open STDOUT, ">>", shift; open STDERR, ">&STDOUT"; exec @ARGV or die' \
		"$(VIDEO_LOGS)/run_$(LEVEL).log" $(VIDEO_PY) -m stillface.cli video supervise --level $(LEVEL) &
	@echo "Started; follow with: tail -f $(VIDEO_LOGS)/run_$(LEVEL).log"

video-status:
	$(VIDEO_PY) -m stillface.cli video status --level $(LEVEL)

video-pause:
	uv run python -m stillface.cli video pause

video-resume:
	uv run python -m stillface.cli video resume

# ── PaGE gaze on the stored heads (contract anywhere, run on SLURM) ───────────

PAGE_GPUS ?= 8

page-contract:
	STILLFACE_PAGE_CONTRACT=1 uv run --project envs/page python -m unittest -v tests.features.video.test_page

page-run:
	@test -s "$(SESSIONS)" || (echo "Set SESSIONS to a file with one session id per line" && exit 1)
	sbatch --array=0-$$(($$(wc -l < "$(SESSIONS)") - 1))%$(PAGE_GPUS) $(SBATCH_FLAGS) envs/page/slurm.sh "$(SESSIONS)"

# ── Setup ──────────────────────────────────────────────────────────────────────

install:
	uv venv --python 3.13
	uv pip install -e .

dev:
	uv venv --python 3.13
	uv pip install -e ".[dev,docs,audio]"
	.venv/bin/pre-commit install

upgrade:
	uv pip install --upgrade -e ".[dev,docs,audio]"

# ── Dev helpers (modify files) ─────────────────────────────────────────────────

fix:
	uv run ruff format .
	uv run ruff check --fix .

# ── Checks (read-only, mirror GitHub CI) ───────────────────────────────────────

lint:
	uv run ruff check .
	uv run ruff format --check .

type-check:
	uv run ty check stillface

test:
	uv run coverage run -m unittest discover -s tests
	uv run coverage report
	uv run coverage html
	uv run coverage xml -o coverage.xml

docs:
	uv run sphinx-build -W -b html docs/ site/

check: lint type-check test docs

# ── Docs ───────────────────────────────────────────────────────────────────────

docs-serve:
	uv run sphinx-autobuild docs/ site/

# Render docs/mermaid/*.mmd to JPG (white background) for the README; needs Node.js. If the
# browser bundled with the Mermaid CLI fails, point PUPPETEER_EXECUTABLE_PATH to a local
# Chromium-based browser (Chrome, Brave).
MERMAID_CLI := @mermaid-js/mermaid-cli@11.4.2

diagrams:
	for f in docs/mermaid/*.mmd; do \
		npx -y $(MERMAID_CLI) -i $$f -o $${f%.mmd}.png -b white -w 1600 -s 2 && \
		ffmpeg -loglevel error -y -i $${f%.mmd}.png -q:v 2 $${f%.mmd}.jpg && \
		rm $${f%.mmd}.png; \
	done

# ── Misc ───────────────────────────────────────────────────────────────────────

clean:
	rm -rf coverage_html dist/ site/ tmp/ coverage.xml .coverage
	find . -type d \( -name "__pycache__" -o -name ".ruff_cache" \) -not -path "./.venv/*" -exec rm -rf {} +
