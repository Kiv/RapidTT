# QuietBox 2

What this fork of [RapidTT](https://github.com/Drednauts-Engineering/RapidTT) is for, what it
changes over upstream `b942b19`, and what it measures on a single QuietBox 2 running Mistral 5
Flash *standard* (`often4`, 4× Blackhole P300C, 256 GB host RAM).

## Measured wins on QuietBox 2

Upstream RapidTT targets two-host `2x2` deployments and does not ship a single-host `1x4` weight
joiner or QuietBox 2 tuning. Compared against the same joined `often4` set on `b942b19`:

| Metric | Upstream `b942b19` (joined `often4`) | This fork (`qbox`) | Delta |
|---|---:|---:|---:|
| Weight DMA load (`weight_dma`) | 109 s *(live repack)* | **36.8 s** *(pre-packed `O_DIRECT`)* / **0.5 s** *(warm `/mnt/dma_cache`)* | **−66% / −99.5%** |
| Engine ready (`gate`, kernel cache hot) | 130.3 s *(direct repack)* | **75.7 s** *(cold NVMe)* / **38.7 s** *(warm `/mnt/dma_cache`)* | **−42% / −70% (3.37×)** |
| Server ready (`serve`, 1M KV pool, kernel cache hot) | 162.2 s | **43–46 s** *(warm `/mnt/dma_cache`, `loaded in 16–17 s`)* | **−72% (−116 s)** |
| HTTP decode — `code` (temp 0, 1M KV pool) | 74.3–76.3 tok/s · TTFT 1.00 s | **94.9–102.1 tok/s · TTFT 0.54–0.59 s** | **+26%–+35% tps · −41% TTFT** |
| HTTP decode — `Japanese` (temp 0, 1M KV pool) | 102.4–116.8 tok/s · TTFT 0.79 s | **115.6–116.9 tok/s · TTFT 0.50–0.51 s** | **−36% TTFT** |
| HTTP decode — 2-prompt mean (`pair --rounds 2`) | 95.5 tok/s *(T0)* / 92.4 *(2-trial)* | **105.9–108.8 tok/s** *(1M KV pool, `--batch=4`)* | **+14%–+18%** |
| Long-context lookup (`1×4` solo DSpark, 32k / 64k / 98k) | 127.6 / 147.2 / 168.6 µs/layer | **107.3 / 119.1 / 132.7 µs/layer** *(0% reg on `1×1`)* | **−15.9% / −19.1% / −21.3%** |
| Fixed-history verify — width 1 | 52.5 rows/s (19.0 ms · 244 MB/row) | **69.1 rows/s (14.5 ms · 92 MB/row)** | **+31.6%** (−62% PCIe) |
| Fixed-history verify — width 4 | 122.2 rows/s (32.7 ms · 105 MB/row) | **162.6 rows/s (24.6 ms · 42 MB/row)** | **+33.1%** (−60% PCIe) |
| Fixed-history verify — width 8 | 160.1 rows/s (50.0 ms · 82 MB/row) | **230.0 rows/s (34.8 ms · 21 MB/row)** | **+43.6%** (−75% PCIe) |
| Fixed-history verify — width 32 | 196.6 rows/s (162.7 ms · 78 MB/row) | **323.7 rows/s (98.8 ms · 17 MB/row)** | **+64.6%** (−78% PCIe) |
| `gate --decode 320` — `code` (`d=3`) / `Japanese` (`d=2`) | 86.9 / 104.6 tok/s *(`kept=32`)* | **104.9 / 114.7 tok/s** *(`often4-k48`, coding-cal `kept=48`)* | **+20.7% / +9.7%** |
| Agentic coding replay — solo `bpe` / 4-stream (`EFFORT=low`, `temp=1`) | 111.9 / 33.5 tok/s · agg 69.0 *(`kept=32`)* | **134.3 / 37.9 tok/s · agg 85.1** *(`kept=48`)* | **+20.0% solo · +13.2% 4-str · +23.3% agg** |
| Prefill — 2,048 tokens | 844 tok/s | **1,308 tok/s** | **+55.0%** |
| Prefill — 4,096 tokens | 1,450 tok/s | **2,197 tok/s** | **+51.4%** |
| Prefill — 8,192 tokens | 2,509 tok/s | **3,529 tok/s** | **+40.6%** |

Where the speedups come from:
- **Proportional expert cache sizing & 4-way host read accounting** (`rapidtt/nn/tiers.py`,
  `rapidtt/nets/mistral5.py`): recovers ~16 GB of wasted GDDR (upstream over-allocated 2,406 slots
  for 1,639 smallest-class experts while starving the largest class at 4,820 of 12,443) and stops
  over-reserving ~1.5 GB/chip of chunk scratch on single-host 4-card layouts. All four
  fixed-history step widths produce identical token hashes to baseline.
- **Direct bank-major MXFP4 host DMA packing** (`native/live.cpp`, `rapidtt/nn/moe.py`): writes
  sparse experts straight into the final pinned host DMA layout, cutting host weight-load time by
  29% with byte-identical output (`tests/test_qb2_dma.py`).

- **Pre-packed per-card `O_DIRECT` DMA loader + optional `tmpfs huge=always` RAM cache**
  (`rapidtt/weight_dma.py`, `rapidtt/nn/tiers.py`, `tools/qb2/pack_dma.py`,
  `tools/qb2/dma_cache.py`, `tests/test_qb2_dma.py`): packs the 4 per-card MXFP4 DMA images once
  with SHA-256 verification and reads them at 5.42 GB/s (98.5% NVMe peak, 100% 2 MiB THP), or
  `MAP_SHARED` maps them from `/mnt/dma_cache` in **0.5 s** (100% `ShmemPmdMapped`).
- **Lean `Program.record()` + cached trace placement** (`rapidtt/nn/engine.py`, `native/places.cpp`):
  skips redundant replay timing during step/draft recording and caches the deterministic simulated
  annealing kernel placement in `$TT_METAL_CACHE_DIR/rapidtt_places/` (`record`: `20.9 → 10.7 s`).
- **Long-context row-scaled `Lookup.choose()` split** (`rapidtt/kernels/nn_lookup_choose.hpp`):
  replaces `(r.n < 4 || r.position(0)+1 < 32*NN_DIVIDE)` with `r.n*(r.position(0)+1) < 32*NN_DIVIDE`
  (keeping `NN_DIVIDE=3072`), cutting `1×4` solo DSpark lookup latency **−15.9% / −19.1% / −21.3%**
  at 32k / 64k / 98k with zero regression on `1×1` and bit-identical outputs.
- **Surviving-stream ahead-draft & QB2 serving defaults** (`rapidtt/nn/driver.py`, `qb2/run`):
  launches ahead-draft/early-step for surviving streams when another finishes; `qb2/run serve` uses
  the auto **1,044,480-token (255-page) KV pool** (unused pages dynamically lent to `Homes`),
  `--batch=4`, `--kv-offload-gb=12`, `--radix-snapshot-gb=4`, `--restore-reasoning`, and
  `--loop-guard think`.
- **Guard `draft_multi_ahead` at KV page boundaries** (`rapidtt/nn/driver.py`,
  `tests/test_nn_engine.py`): `Driver._finish()` previously launched `draft_multi_ahead` without
  checking `_have_pages()`, allowing Mistral 5 Flash's paged draft block to index
  `INVALID_PAGE` (`0xffffffff`) at 4,096-token KV page boundaries and write out-of-bounds into the
  adjacent lent expert-cache page (causing a non-fatal NaN-logit abort at 4,115 tokens on Trial 1
  `code`).

Note on temperature-0 HTTP determinism: `Driver._learn()` updates its per-row expert-fetch
overhead estimate (`self.dear`) from live wall-clock step timings and carries server-wide draft
acceptance (`self.drafted`) into new requests, which can shift the chosen speculative draft depth
across requests (1-ULP BF16 differences across step widths can flip near-tie greedy tokens). Once
`self.dear` settles on repeated solo runs, temperature-0 outputs are bit-identical; if strict solo
determinism is needed later, either pass `--no-dspark` or pin `dear`/initial `(right, wrong)` in
`Driver._worth()` (concurrent `batch > 1` remains non-batch-invariant).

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
