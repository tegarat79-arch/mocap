PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup test demo full defence clean
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
	$(PY) tools/fetch_models.py

test:
	$(PY) -m mocap_katana.selftest

# rebuild the synthetic clips used by the self-test
demo:
	$(PY) tools/make_synthetic_clip.py --src testdata/src_pose_chudan.png \
		--out testdata/synth_swing.mp4 --frames 45
	$(PY) tools/make_long_test.py --out testdata/synth_long.mp4

full:
	$(PY) -m mocap_katana.cli videos/*.mp4 --out out --mode full

defence:
	$(PY) -m mocap_katana.cli videos/*.mp4 --out out --mode defence

clean:
	rm -rf out
