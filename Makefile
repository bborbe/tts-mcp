include Makefile.variables
include Makefile.precommit

SERVICE = bborbe/tts-mcp

.PHONY: all
all: precommit

.PHONY: install
# Install dependencies (alias for sync)
install: sync

.PHONY: sync
# Sync dependencies
sync:
	@uv sync --all-extras

.PHONY: run
# Run the FastAPI TTS server (foreground)
run:
	uv run -m src.server

.PHONY: chat
# Run the interactive CLI (text-to-speech from the terminal)
chat:
	uv run -m src.main

.PHONY: skip
# Stop the utterance that is playing; the next queued message starts immediately
skip:
	bash scripts/tts-skip

.PHONY: pause
# Pause the utterance that is playing; resume later with make resume
pause:
	bash scripts/tts-pause

.PHONY: resume
# Resume the utterance that was paused with make pause
resume:
	bash scripts/tts-resume

.PHONY: download
# Download a Voxtral TTS model into data/models/
download:
	bash scripts/download-model.sh

# Every install path below hangs off $(HOME); an empty HOME would aim
# `rm -rf` at /Applications and the plist at /Library. Fail instead.
ifeq ($(strip $(HOME)),)
$(error HOME is not set; refusing to compute install paths)
endif

HELPER_APP := build/TTSDuck.app
HELPER_HOME := $(HOME)/Applications/TTSDuck.app

.PHONY: duck-helper
# Build and ad-hoc sign the TTSDuck helper app bundle
duck-helper:
	rm -rf $(HELPER_APP)
	mkdir -p $(HELPER_APP)/Contents/MacOS
	cp helper/Info.plist $(HELPER_APP)/Contents/Info.plist
	swiftc -swift-version 5 -O -o $(HELPER_APP)/Contents/MacOS/TTSDuck helper/main.swift -framework CoreAudio -framework Foundation
	codesign -s - --force --deep $(HELPER_APP)
	@echo "built $(HELPER_APP)"

.PHONY: duck-helper-install
# Install the helper to the stable path its audio-capture grant binds to.
# Rebuilding changes the cdhash and macOS will ask for the grant again.
duck-helper-install: duck-helper
	mkdir -p $(HOME)/Applications
	rm -rf "$(HELPER_HOME)"
	cp -R $(HELPER_APP) $(HELPER_HOME)
	@echo "installed $(HELPER_HOME)"
	@echo "first run asks for audio-capture permission; allow it"

HELPER_AGENT := $(HOME)/Library/LaunchAgents/com.github.bborbe.tts-mcp.duck.plist

.PHONY: launchd-migrate-legacy
# Boot out and delete the pre-rename com.bborbe.* jobs and plists so a machine
# that already had them does not run the old and new agents side by side. The
# server plist is hand-installed, so when the new plist is missing the legacy
# one is moved to the new path and Label instead of deleted. The legacy server
# plist is removed only once the new plist exists, and the new server label is
# bootstrapped when the legacy job was stopped so the server does not stay down.
# The duck plist is only removed once the new duck plist exists. Failures are
# not swallowed.
launchd-migrate-legacy:
	@set -e; \
	legacy="$(HOME)/Library/LaunchAgents/com.bborbe.tts-mcp.plist"; \
	if [ ! -f "$(LAUNCHD_PLIST)" ] && [ -f "$$legacy" ]; then \
		mv "$$legacy" "$(LAUNCHD_PLIST)"; \
		/usr/libexec/PlistBuddy -c 'Set :Label $(LAUNCHD_LABEL)' "$(LAUNCHD_PLIST)"; \
	fi; \
	migrated=0; \
	if launchctl print gui/$$(id -u)/com.bborbe.tts-mcp >/dev/null 2>&1; then \
		launchctl bootout gui/$$(id -u)/com.bborbe.tts-mcp; \
		$(MAKE) launchd-wait-gone LAUNCHD_LABEL=com.bborbe.tts-mcp; \
		migrated=1; \
	fi; \
	if [ -f "$(LAUNCHD_PLIST)" ]; then rm -f "$$legacy"; fi; \
	if [ "$$migrated" = 1 ] && [ -f "$(LAUNCHD_PLIST)" ] && ! launchctl print gui/$$(id -u)/$(LAUNCHD_LABEL) >/dev/null 2>&1; then \
		launchctl bootstrap gui/$$(id -u) "$(LAUNCHD_PLIST)"; \
	fi; \
	if [ -f "$(HELPER_AGENT)" ]; then \
		if launchctl print gui/$$(id -u)/com.bborbe.tts-mcp.duck >/dev/null 2>&1; then \
			launchctl bootout gui/$$(id -u)/com.bborbe.tts-mcp.duck; \
			$(MAKE) launchd-wait-gone LAUNCHD_LABEL=com.bborbe.tts-mcp.duck; \
		fi; \
		rm -f "$(HOME)/Library/LaunchAgents/com.bborbe.tts-mcp.duck.plist"; \
	fi

.PHONY: duck-helper-agent
# Install and (re)start the launchd agent that keeps the helper running.
# launchd, not the TTS server, must start it: a child inherits the server's TCC
# identity and the tap would return silence.
duck-helper-agent: duck-helper-install
	mkdir -p "$(HOME)/Library/Logs/tts-mcp" "$(HOME)/Library/Application Support/tts-mcp"
	sed 's#__HOME__#$(HOME)#g' helper/com.github.bborbe.tts-mcp.duck.plist > "$(HELPER_AGENT)"
	$(MAKE) launchd-migrate-legacy
	# Boot out only when loaded, so a failure here is a real failure and the
	# bootstrap below never reports a misleading "already loaded".
	if launchctl print gui/$$(id -u)/com.github.bborbe.tts-mcp.duck >/dev/null 2>&1; then \
		launchctl bootout gui/$$(id -u)/com.github.bborbe.tts-mcp.duck; \
	fi
	$(MAKE) launchd-wait-gone LAUNCHD_LABEL=com.github.bborbe.tts-mcp.duck
	launchctl bootstrap gui/$$(id -u) "$(HELPER_AGENT)"
	@echo "loaded com.github.bborbe.tts-mcp.duck (log: ~/Library/Logs/tts-mcp/duck.log)"

LAUNCHD_LABEL ?= com.github.bborbe.tts-mcp
LAUNCHD_PLIST ?= $(HOME)/Library/LaunchAgents/$(LAUNCHD_LABEL).plist

.PHONY: launchd-baseline
# Enforce the launchd baseline (ThrottleInterval 30, NumberOfFiles 4096) on the
# hand-installed server plist and reload it. Idempotent; touches only these keys, and reloads only when the plist changed.
# launchd's 10 s default lets a crashing job relaunch ~6x/min forever; a crash
# loop like that preceded the 2026-10-17 kernel panic.
launchd-baseline:
	$(MAKE) launchd-migrate-legacy
	@test -f "$(LAUNCHD_PLIST)" || { echo "plist not installed: $(LAUNCHD_PLIST)" >&2; exit 1; }
	@shasum "$(LAUNCHD_PLIST)" > "$(LAUNCHD_PLIST).sha.tmp"
	/usr/libexec/PlistBuddy -c 'Set :ThrottleInterval 30' "$(LAUNCHD_PLIST)" 2>/dev/null \
		|| /usr/libexec/PlistBuddy -c 'Add :ThrottleInterval integer 30' "$(LAUNCHD_PLIST)"
	/usr/libexec/PlistBuddy -c 'Set :SoftResourceLimits:NumberOfFiles 4096' "$(LAUNCHD_PLIST)" 2>/dev/null \
		|| /usr/libexec/PlistBuddy -c 'Add :SoftResourceLimits:NumberOfFiles integer 4096' "$(LAUNCHD_PLIST)"
	plutil -lint "$(LAUNCHD_PLIST)"
	@if shasum -c --status "$(LAUNCHD_PLIST).sha.tmp"; then rm -f "$(LAUNCHD_PLIST).sha.tmp"; echo "$(LAUNCHD_LABEL): baseline already set, not reloading"; else \
		rm -f "$(LAUNCHD_PLIST).sha.tmp"; \
		if launchctl print gui/$$(id -u)/$(LAUNCHD_LABEL) >/dev/null 2>&1; then launchctl bootout gui/$$(id -u)/$(LAUNCHD_LABEL); fi; \
		$(MAKE) launchd-wait-gone LAUNCHD_LABEL=$(LAUNCHD_LABEL) && launchctl bootstrap gui/$$(id -u) "$(LAUNCHD_PLIST)"; fi

.PHONY: launchd-wait-gone
# bootout is asynchronous: bootstrapping before the job is gone fails with
# `5: Input/output error`. Wait up to 20 s.
launchd-wait-gone:
	@i=0; while launchctl print gui/$$(id -u)/$(LAUNCHD_LABEL) >/dev/null 2>&1; do \
		i=$$((i+1)); [ $$i -le 40 ] || { echo "bootout of $(LAUNCHD_LABEL) did not finish" >&2; exit 1; }; sleep 0.5; done

.PHONY: duck-helper-agent-remove
# Stop the launchd agent and remove it, the plist and the installed helper
duck-helper-agent-remove:
	if launchctl print gui/$$(id -u)/com.github.bborbe.tts-mcp.duck >/dev/null 2>&1; then \
		launchctl bootout gui/$$(id -u)/com.github.bborbe.tts-mcp.duck; \
	fi
	$(MAKE) launchd-wait-gone LAUNCHD_LABEL=com.github.bborbe.tts-mcp.duck
	rm -f "$(HELPER_AGENT)"
	rm -rf "$(HELPER_HOME)"
	@echo "removed com.github.bborbe.tts-mcp.duck and $(HELPER_HOME)"

.PHONY: clean-local
# Clean build artifacts (local)
clean-local:
	rm -rf .venv dist build *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
