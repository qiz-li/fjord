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

PI ?= fjord
HUB_IP ?= 192.168.2.1
EXP ?= smoke

SHARED ?=

.PHONY: uplink-local-hub pi-uplink-up pi-uplink-down pi-record night night-gate traces-real pi-sync pi-hub profile-hub profile-edge select pi-exp pi-pull analyze traces setup test data weights calib accuracy local-hub local-edge netem-check build up link-check demo demo-stop down ui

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

# --- Real edge node over a direct cable ---------------------------------------------------------
traces:
	uv run python -m fjord.trace

traces-real:
	bash scripts/fetch_traces.sh

# Whatever git would track, so nothing ignored can reach the node.
pi-sync:
	git ls-files --cached --others --exclude-standard | rsync -a --files-from=- ./ $(PI):fjord/
	rsync -a artifacts/calib.json artifacts/prefix_*.pt artifacts/suffix_layer2.pt $(wildcard artifacts/knowledge.json) $(PI):fjord/artifacts/
	rsync -a $(wildcard traces/*real_*.csv) $(PI):fjord/traces/
	rsync -a --rsync-path="mkdir -p fjord/data/imagenette2-320/val && rsync" data/imagenette2-320/val/ $(PI):fjord/data/imagenette2-320/val/
	$(if $(wildcard data/imagenet-sub/labels.json),rsync -a --rsync-path="mkdir -p fjord/data/imagenet-sub && rsync" data/imagenet-sub/ $(PI):fjord/data/imagenet-sub/)

# The Pis have no battery clock. Set the time server from the hub machine, then restart the followers so they step to it
# (chrony only steps in its first updates). Run before a session, never during a run.
PIS ?= fjord fjord2 fjord3
pi-time:
	ssh $(PI) "sudo date -u -s @$$(date -u +%s.%N) >/dev/null && sudo chronyc -a makestep >/dev/null"
	for h in $(filter-out $(PI),$(PIS)); do ssh $$h 'sudo systemctl restart chrony'; done
	sleep 8; for h in $(PIS); do ssh $$h 'printf "%s %s " $$(hostname) $$(date +%s.%N); chronyc -n tracking | grep "System time"'; done

pi-hub:
	uv run python -m fjord.hub --host $(HUB_IP) --split $(SPLIT)

profile-hub:
	uv run python -m fjord.benchmark --node hub

profile-edge:
	ssh $(PI) 'cd fjord && .venv/bin/python -m fjord.benchmark --node edge'
	rsync -a $(PI):fjord/results/profile-edge.json results/

select:
	uv run python -m fjord.selection --freeze $(SPLIT)

pi-exp:
	ssh $(PI) 'cd fjord && .venv/bin/python -m fjord.experiment experiments/$(EXP).json --host $(HUB_IP)'
	$(MAKE) pi-pull

pi-pull:
	rsync -a $(PI):fjord/results/runs results/

analyze:
	uv run --group analysis python -m fjord.analyze $(EXP)

# Unattended run: hub, watchdog and reports. Keep the machine awake and plugged in.
night:
	nohup caffeinate -dims uv run --group analysis python -m fjord.night $(EXP) $(if $(SHARED),--shared) >> results/night-$(EXP).out 2>&1 &

# --- Many sensors on one uplink -----------------------------------------------------------------
# The edge machine hosts every sensor in two network namespaces behind its shaped interface.
pi-uplink-up: pi-router-up pi-leaves-up
pi-uplink-down: pi-net-down

# Record what the edge sends for each image, for the replay sensors (about 17 minutes, paced).
pi-record:
	ssh $(PI) 'cd fjord && .venv/bin/python -m fjord.record --out data/payloads'

uplink-local-hub:
	uv run python -m fjord.hub --host 127.0.0.1 --split $(SPLIT) --shared --log results/hub-local.jsonl

# --- Three Pis on one shaped uplink (shared3) ---------------------------------------------------
# fjord routes and shapes and hosts the replay sensors; fjord2 and fjord3 each run one real sensor.
ROUTER ?= fjord
LEAVES ?= fjord2 fjord3
REP ?= 0

pi-sync-all:
	for h in $(PIS); do $(MAKE) -s pi-sync PI=$$h || exit 1; done

pi-router-up:
	ssh $(ROUTER) 'cd fjord && sudo scripts/pi_uplink.sh router && sudo scripts/pi_uplink.sh status'
pi-leaves-up:
	for h in $(LEAVES); do ssh $$h 'cd fjord && sudo scripts/pi_uplink.sh leaf && sudo scripts/pi_uplink.sh status' || exit 1; done
pi-net-down:
	for h in $(LEAVES) $(ROUTER); do ssh $$h 'cd fjord && sudo scripts/pi_uplink.sh down'; done

pi-test-all:
	for h in $(PIS); do ssh $$h 'cd fjord && FJORD_TEST_SLOW=6 .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -1 | sed "s/^/$$(hostname): /"'; done

# Bottleneck battery on the router (applies each discipline's tree itself). The hub machine runs the sink.
shared3-battery:
	ssh $(ROUTER) 'cd fjord && .venv/bin/python -m fjord.bottleneck check --host $(HUB_IP) --discipline fifo --buffer 170 && .venv/bin/python -m fjord.bottleneck check --host $(HUB_IP) --discipline fair --buffer 170'

# One night (repetition) of a shared3 config, watched from the hub machine: EXP=shared3 REP=0
shared3-night:
	nohup caffeinate -dims uv run --group analysis python -m fjord.night $(EXP) --shared --rep $(REP) >> results/night-$(EXP)-r$(REP).out 2>&1 &

shared3-check:
	uv run python -m fjord.uplink_check $(EXP) --rep $(REP)
shared3-criteria:
	uv run python -m fjord.uplink_criteria $(EXP) --tables dev
shared3-predict:
	uv run python -m fjord.shared_link --predict
shared3-gate:
	bash scripts/shared3_gate.sh
