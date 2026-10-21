RATE  ?= 10mbit
DELAY ?= 5ms
LIMIT ?= 1000
SPLIT ?= layer2
N     ?= 200
IMAGES ?=
ARGS  ?=
UI_FLAGS ?=

COMPOSE := RATE=$(RATE) DELAY=$(DELAY) LIMIT=$(LIMIT) SPLIT=$(SPLIT) docker compose -f docker/compose.yaml
NETEM_IMAGE := python:3.13-slim-trixie

.PHONY: setup test data weights calib accuracy local-hub local-edge netem-check build up link-check demo demo-stop down ui

setup:
	uv sync

test:
	uv run pytest -q

data: data/imagenette2-320/val
data/imagenette2-320/val:
	curl -fL --progress-bar -o data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
	tar xzf data/imagenette2-320.tgz -C data && rm data/imagenette2-320.tgz

weights:
	uv run python -m fjord.model

calib: weights data
	uv run python -m fjord.calib

accuracy:
	uv run python -m fjord.accuracy $(if $(IMAGES),--limit $(IMAGES))

# Unshaped two-process run on the host (sanity check before Docker).
local-hub:
	uv run python -m fjord.hub --host 127.0.0.1 --split $(SPLIT)
local-edge:
	uv run python -m fjord.edge --split $(SPLIT) --n $(N) $(ARGS)

netem-check:
	docker run --rm --cap-add NET_ADMIN $(NETEM_IMAGE) sh -c \
	  'apt-get update -qq && apt-get install -yqq iproute2 >/dev/null && \
	   tc qdisc add dev eth0 root netem delay 10ms rate 10mbit && tc qdisc show dev eth0'

build:
	$(COMPOSE) build

# Recreate so new RATE/DELAY take effect.
up:
	$(COMPOSE) up -d --force-recreate
	@$(COMPOSE) logs hub | tail -3

link-check:
	$(COMPOSE) exec -d hub iperf3 -s -1
	@sleep 1
	$(COMPOSE) exec edge iperf3 -c hub -t 5 | tail -4

demo:
	$(COMPOSE) exec -T edge python -m fjord.edge --host hub --split $(SPLIT) --n $(N) $(ARGS)

# Kill an in-flight demo; stopping `docker compose exec` alone leaves it running in the container.
demo-stop:
	-$(COMPOSE) exec -T edge pkill -f fjord.edge

down:
	$(COMPOSE) down

# Browser console for starting and following runs (UI_FLAGS=--local for an unshaped host run).
ui:
	uv run python -m fjord.ui $(UI_FLAGS)
