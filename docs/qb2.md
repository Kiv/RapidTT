# QuietBox 2

What this fork of [RapidTT](https://github.com/Drednauts-Engineering/RapidTT) is for, and what it
changes over upstream `b942b19`.

## The machine

One host and four Blackhole chips: two P300C boards, every chip on its own PCIe Gen4 ×4 link.
[config/machines/example-qb2.json](../config/machines/example-qb2.json) describes it — `cards: 4`,
`pcie: [[4,4],[4,4],[4,4],[4,4]]`, 32 GiB of GDDR per chip, 220 GiB of host RAM — so the layout is
`1x4` and the mesh is a 2×2 square rather than two hosts of two.

`qb2/run mesh` imports [tools/qb2/mesh.py](../tools/qb2/mesh.py), which reads the runtime out and
refuses a QuietBox 2 whose shape, grid or device files are not what that profile claims. Nothing is
loaded, so it is the first thing to try on a new host.

## The workload

Small batches: one to four concurrent token streams of Mistral 5 Flash *standard*. The whole point
of the fork is that a handful of streams leaves most GDDR places idle, so routed experts live in
host RAM and come in by four PCIe links at once; nothing here is tuned for a crowd.

`qb2/run {mesh|python|gate|pair|serve}` keeps the card, measurement and Slurm leases for the whole
child, and passes `--model mistral-5-flash:standard --layout 1x4` to `bin/rapidtt python`, so a run
never depends on what `config/active.json` of the checkout happens to name. `M5_HOME`,
`M5_RELEASE`, `KIV_P2`, `M5_WEIGHTS` and `M5_PORT` move it to another host.

## Weights, prepared offline

The release is published as two halves of every routed expert, for two hosts of two cards each.
Four cards of one host want one set and four readers:

- [tools/qbox_flash.py](../tools/qbox_flash.py) joins `part0` and `part1` into one set
  (`DIR/merged/plain`). Tiles are 32×32 of mxfp4, 576 bytes, moved as opaque bytes: `up` is joined
  along its columns, `down` along its rows and expert by expert, so that the halves of an expert
  stay paired. It writes a partial file, checks it as the engine will read it, and renames it.
- [tools/qbox_sidecars.py](../tools/qbox_sidecars.py) writes `DIR/merged/live4` and `often4` beside
  that set: the very weight files as hard links, plus maps in which each of the four readers of an
  expert gets a quarter of its inner values and the same number of units. `plain` stays the
  byte-exact reference.

## Over upstream `b942b19`

- `rapidtt/placement.py`, `rapidtt/cli.py`: `host_free()` subtracts `CmaFree`, because memory held
  by the KHO CMA region cannot be pinned for the long-term DMA of weights and would otherwise be
  counted as available.
- `rapidtt/cli.py`: `bin/rapidtt python` takes `--model MODEL[:LEVEL]` and `--layout RANKSxCARDS`,
  which override what `config/active.json` names for that one run and leave the file alone.
- `rapidtt/nn/tiers.py`: `popularity()` orders usage without a float conversion (a `uint64` trace
  must not collapse), `reader_parts()` expects four host reads when one host serves four cards over
  four links and `ram_left()` takes that partition, and `proportional()` splits the expert cache
  over the whole population of sizes instead of over a prefix of the model, which in Flash is
  biased towards small experts.
- `rapidtt/nn/moe.py`, `native/live.cpp`: sparse mxfp4 experts are packed straight into their
  bank-major host DMA image instead of through a two-stage loader. `tests/test_qb2_dma.py` compares
  the bytes of both paths.
- `tools/qb2/reference.py` (+ `unpack.cpp`, `build_reference.sh`, `texts.json`): a CPU oracle — FP32
  products, independent equations, no device code — for fixed token histories.
- `tools/qb2/gate.py`: those histories against the machine, over `batch serial wide reject greedy
  chunk repeat` cases, with a rollback and a poison check, an optional decode microbenchmark
  (`--decode`) and an optional route trace (`--capture`, used by the replay below).
- `tools/qb2/http_bench.py`: starts an isolated 1×4 server, times complete streamed answers —
  decode rate over the same window as `tests/client_speed.turn`, plus TTFT, end-to-end latency, gap
  percentiles and the speculative verifier counters from `/metrics` — and shuts it down.
- `tools/qb2/replay.py` (+ `replay.cpp`): drives the production carry state over a recorded route
  trace with no card in sight, and reports MB of host traffic per input row for each cache split.
  It reports MB per row, never tokens/s.

## Checking it without chips

All of the new tests are CPU-only — no card, runtime or network:

```bash
RAPIDTT_LIB=$(python3 tools/native.py) python3 -B -m unittest \
    tests/test_placement.py tests/test_cli.py \
    tests/test_qb2_reference.py tests/test_qb2_tiers.py \
    tests/test_qb2_dma.py tests/test_qb2_replay.py
```

`tests/test_qb2_reference.py` compares its oracle against a generated Flash toy only when
`M5_TOY` names one; the real oracle runs over a joined set —
`python3 -B -m tools.qb2.reference DIR/merged/plain CPU.npz` — and that file is what `gate` is given.
