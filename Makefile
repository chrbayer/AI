# Install llmctl. The program goes under $(PREFIX); everything a user owns —
# model definitions, presets, models, logs — stays in their home directory
# (see README, "Installation & directories").
#
#   sudo make install         copy the program to /usr/local
#   sudo make install-link    link /usr/local/bin/llmctl to this checkout instead,
#                             so edits here take effect without reinstalling
#   sudo make uninstall
#
# `install` writes each file as a new inode, so a command still running from the
# old llmctl (a long `preset`, say) is not pulled out from under itself.

PREFIX   ?= /usr/local
BINDIR    = $(DESTDIR)$(PREFIX)/bin
LIBDIR    = $(DESTDIR)$(PREFIX)/lib/llmctl
SHAREDIR  = $(DESTDIR)$(PREFIX)/share/llmctl
DOCDIR    = $(DESTDIR)$(PREFIX)/share/doc/llmctl
BASHCOMP  = $(DESTDIR)$(PREFIX)/share/bash-completion/completions
ZSHCOMP   = $(DESTDIR)$(PREFIX)/share/zsh/site-functions

.PHONY: install install-link uninstall test

# Everything that answers without a GPU, a model or the network.
test:
	shellcheck -S warning llmctl tests/smoke.sh completions/llmctl.bash
	tests/smoke.sh
	python3 tests/test_python.py
	python3 evals/cpp/run_eval.py --selftest

install:
	install -Dm755 llmctl $(BINDIR)/llmctl
	install -Dm644 proxy.py $(LIBDIR)/proxy.py
	install -Dm644 anthropic_compat.py $(LIBDIR)/anthropic_compat.py
	install -Dm644 halogen_bench.py $(LIBDIR)/halogen_bench.py
	# where this copy came from, for `llmctl self-update` (a git checkout, or nothing)
	mkdir -p $(SHAREDIR) && echo "$(CURDIR)" > $(SHAREDIR)/source
	install -Dm644 llama_builds.py $(LIBDIR)/llama_builds.py
	install -Dm644 watch.py $(LIBDIR)/watch.py
	install -Dm644 musicvideo.py $(LIBDIR)/musicvideo.py
	install -Dm644 storyboard.py $(LIBDIR)/storyboard.py
	install -Dm644 videocheck.py $(LIBDIR)/videocheck.py
	install -Dm644 musicloop.py $(LIBDIR)/musicloop.py
	install -Dm644 docs/build.py $(SHAREDIR)/docs/build.py
	install -Dm644 docs/examples.json $(SHAREDIR)/docs/examples.json
	install -Dm644 docs/tools/glb_small.py $(SHAREDIR)/docs/tools/glb_small.py
	# Darkroom's help (/darkroom/help): its pages and the media they list
	install -Dm644 -t $(SHAREDIR)/docs/help docs/help/darkroom.en.html docs/help/darkroom.de.html docs/help/media.txt
	for f in $$(cat docs/help/media.txt); do install -Dm644 docs/media/$$f $(SHAREDIR)/docs/media/$$f; done
	install -Dm644 comfyui_models.py $(LIBDIR)/comfyui_models.py
	install -Dm644 tts_server.py $(LIBDIR)/tts_server.py
	install -Dm644 images_server.py $(LIBDIR)/images_server.py
	install -Dm644 hf_parts.py $(LIBDIR)/hf_parts.py
	install -Dm644 images_repair.html $(LIBDIR)/images_repair.html
	install -Dm644 darkroom_server.py $(LIBDIR)/darkroom_server.py
	install -Dm644 darkroom.html $(LIBDIR)/darkroom.html
	install -Dm644 darkroom_prompts.json $(LIBDIR)/darkroom_prompts.json
	# the page was called fotos until 1.86
	rm -f $(LIBDIR)/fotos_server.py $(LIBDIR)/fotos.html $(LIBDIR)/fotos_prompts.json
	install -Dm644 webpush.py $(LIBDIR)/webpush.py
	install -Dm644 tts_voice_design.py $(LIBDIR)/tts_voice_design.py
	install -Dm644 -t $(SHAREDIR)/templates templates/*
	# the C/C++ coding test (llmctl eval): its runner, the tasks, not the results
	rm -rf $(SHAREDIR)/evals/cpp
	install -Dm644 -t $(SHAREDIR)/evals/cpp evals/cpp/run_eval.py evals/cpp/report.py evals/cpp/README.md
	install -Dm644 -t $(SHAREDIR)/evals/cpp/common evals/cpp/common/*
	cp -r evals/cpp/tasks $(SHAREDIR)/evals/cpp/tasks && chmod -R u=rwX,go=rX $(SHAREDIR)/evals/cpp/tasks
	install -Dm644 -t $(SHAREDIR)/examples examples/*.conf examples/*.json examples/*.png
	install -Dm644 -t $(SHAREDIR)/comfyui/workflows comfyui/workflows/*.json
	install -Dm644 -t $(SHAREDIR)/comfyui/api comfyui/api/*.json
	install -Dm644 -t $(SHAREDIR)/comfyui/api/audio comfyui/api/audio/*.json
	install -Dm644 -t $(SHAREDIR)/comfyui/api/video comfyui/api/video/*.json
	install -Dm644 -t $(SHAREDIR)/comfyui/patches comfyui/patches/*.patch
	install -Dm644 -t $(SHAREDIR)/comfyui/nodes/llmctl_nodes comfyui/nodes/llmctl_nodes/*.py
	# drop what an earlier release installed there and this one no longer has
	# (a retired workflow would otherwise be copied out on every update, a
	# dropped patch applied again)
	for d in workflows api api/audio api/video patches nodes/llmctl_nodes; do \
	    for f in $(SHAREDIR)/comfyui/$$d/*; do \
	        [ ! -f "$$f" ] || [ -e "comfyui/$$d/$${f##*/}" ] || rm -f "$$f"; \
	    done; \
	done
	install -Dm644 comfyui/sources.json $(SHAREDIR)/comfyui/sources.json
	install -Dm644 comfyui/custom_nodes.txt $(SHAREDIR)/comfyui/custom_nodes.txt
	install -Dm644 comfyui/retired_workflows.txt $(SHAREDIR)/comfyui/retired_workflows.txt
	install -Dm644 comfyui/workflow_versions.txt $(SHAREDIR)/comfyui/workflow_versions.txt
	install -Dm644 comfyui/watch.conf $(SHAREDIR)/comfyui/watch.conf
	install -Dm644 -t $(SHAREDIR)/tts/voices tts/voices/*
	# llama.cpp v0.8.0 has /tts and Kolibri-1: the builds of their own are gone
	rm -f $(SHAREDIR)/patches/build-tts-server.sh $(SHAREDIR)/patches/get-kolibri-server.sh \
	      $(SHAREDIR)/patches/llama.cpp-pr26603-*.patch
	-rmdir $(SHAREDIR)/patches 2>/dev/null
	install -Dm644 README.md $(DOCDIR)/README.md
	install -Dm644 completions/llmctl.bash $(BASHCOMP)/llmctl
	install -Dm644 completions/_llmctl $(ZSHCOMP)/_llmctl

install-link:
	install -d $(BINDIR) $(BASHCOMP) $(ZSHCOMP)
	ln -sfn $(CURDIR)/llmctl $(BINDIR)/llmctl
	ln -sfn $(CURDIR)/completions/llmctl.bash $(BASHCOMP)/llmctl
	ln -sfn $(CURDIR)/completions/_llmctl $(ZSHCOMP)/_llmctl

uninstall:
	rm -f $(BINDIR)/llmctl $(BASHCOMP)/llmctl $(ZSHCOMP)/_llmctl
	rm -rf $(LIBDIR) $(SHAREDIR) $(DOCDIR)
