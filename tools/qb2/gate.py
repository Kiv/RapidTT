"""Quality and speed on a physical 1x4 mesh. Usage: qb2/run gate CPU.npz [options].

The CPU oracle uses the original joined weights. Compare the same unmodified token
histories, independent of which token an earlier position would have generated.
This also exercises rejected speculative suffixes and a reuse of every slot.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rapidtt.engine import Sequence
from rapidtt.link import Alone
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn.cards import Cards
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.nn.moe import BANKS, empty_line
from rapidtt.nn.pieces import move
from rapidtt.nn.weights import Weights
from rapidtt.spec import ACTIVE, LAYOUT, MACHINE, MODEL


def emit(test, **values):
    print('QB2', json.dumps(dict(test=test, **values), default=lambda v: v.tolist(), allow_nan=False), flush=True)


def quality(ref, top, logits, logsumexp):
    """KL on the reference's top 64 tokens plus the remaining mass as one bin."""
    def bins(x, z):
        p = x.astype('d') - z[:, None]
        tail = np.maximum(1 - np.exp(p).sum(axis=1, keepdims=True), 1e-30)
        return np.concatenate([p, np.log(tail)], 1)
    a = bins(ref['logits'], ref['logsumexp'])
    b = bins(logits, logsumexp)
    kl = (np.exp(a)*(a-b)).sum(1)
    if not np.isfinite(kl).all():
        raise ArithmeticError('invalid distribution')
    correct = top == ref['top'][:, 0]
    return dict(rows=len(top), top1=correct.mean(), kl=kl.mean(), p95=np.quantile(kl, .95), worst=kl.max(),
                worst_row=int(kl.argmax()), top5=(top[:, None] == ref['top'][:, :5]).any(1).mean())


def metrics(engine, name, work):
    """Time only work, synchronize, then read counters. Direct sparse reads are extra."""
    homes = engine.net.homes
    engine.drain()
    before = (homes.copied(), homes._said(5), homes.guessed())
    start = time.perf_counter()
    rows, detail = work()
    engine.drain()
    elapsed = time.perf_counter()-start
    copies, units, guessed = ((a-b) % 2**32 for a, b in zip((homes.copied(), homes._said(5), homes.guessed()), before))
    emit(name, seconds=elapsed, rows=rows, rows_s=rows/elapsed, bulk_copies=copies, guessed=guessed,
         bulk_mb_row=units*homes.near*BANKS*homes.parts/1e6/rows, **detail)


class Gate:
    def __init__(self, engine, ref, dump=None):
        self.dump = dump
        self.e, self.ref = engine, ref
        self.spans = [np.arange(i, j) for i, j in zip([0, *ref['ends']], ref['ends'])]
        self.seqs = [Sequence() for _ in self.spans]
        engine.reserve(self.seqs)
        for i, (s, span) in enumerate(zip(self.seqs, self.spans)):
            engine.paged_kv.allocate_for_slot(engine.slots[s], max(16384 if not i else 4096, len(span)+32))
        engine.sync_page_table()
        self.previous, self.failures = None, []

    def check(self, name, ok):
        if not ok:
            self.failures.append(name)

    def scores(self, name, run):
        logits = np.full_like(self.ref['logits'], np.nan)
        top = np.full(len(logits), -1)
        sums = np.full(len(logits), np.nan, 'f')
        seen = np.zeros(len(top), bool)

        def put(indices, all_words):
            if seen[indices].any() or not np.isfinite(all_words).all():
                raise AssertionError('duplicate rows or nonfinite logits')
            seen[indices] = True
            peak = all_words.max(1)
            top[indices] = all_words.argmax(1)
            sums[indices] = peak+np.log(np.exp(all_words-peak[:, None]).sum(1))
            logits[indices] = np.take_along_axis(all_words, self.ref['top'][indices], 1)

        run(put)
        if not seen.all():
            raise AssertionError('unscored rows')
        values = quality(self.ref, top, logits, sums)
        if self.dump:
            np.savez(self.dump.parent/(self.dump.name+'-'+name+'.npz'), top=top.astype('<u4'), logits=logits, logsumexp=sums)
        self.latest = top, logits, sums
        values['digest'] = hashlib.sha256(top.astype('<u4').tobytes()+logits.tobytes()+sums.tobytes()).hexdigest()
        self.check(name, values['top1'] >= .92 and values['kl'] < .02)
        if self.previous is None:
            self.previous = top, logits, sums
        else:
            previous, last, z = self.previous
            self.last_same = np.array_equal(previous, top) and np.array_equal(logits, last) and np.array_equal(sums, z)
            values.update(first_same=(top == previous).mean(), max_abs=float(abs(last-logits).max()),
                          max_z=float(abs(z-sums).max()))
        emit(name, **values)
        return top

    def steps(self, width, put=None, reject=()):
        for s in self.seqs:
            s.tokens.clear()
        found = np.zeros(len(self.ref['ids']), int)
        rounds = 0
        while True:
            runs, room = [], self.e.micro
            for s, span in zip(self.seqs, self.spans):
                pos = len(s.tokens)
                n = min(len(span)-pos, width, room-len(reject))
                if n > 0:
                    rows = span[pos:pos+n]
                    tokens = self.ref['ids'][rows].tolist()
                    if reject:
                        tokens.extend(reject)
                    runs.append((s, rows, tokens))
                    room -= len(tokens)
            if not runs:
                break
            seqs, indices, chunks = zip(*runs)
            result = self.e.run(seqs, chunks, True, full=put is not None)
            real = np.concatenate(indices)
            if reject:
                first = 0
                out = []
                for s, rows, ids in runs:
                    out.extend(result[first:first+len(rows)])
                    first += len(ids)
                    del s.tokens[-len(reject):]
                result = np.asarray(out)
            if put is None:
                found[real] = result
            else:
                put(real, result)
            rounds += 1
        return found, rounds

    def chunks(self, put):
        # Read unmodified full-vocabulary scores from the rows of the chunk.
        e, cards = self.e, self.e.cards
        for s, span in zip(self.seqs, self.spans):
            s.tokens.clear()
            ids = self.ref['ids'][span].tolist()
            if len(ids) > e.net.part:
                raise ValueError('use short sequences for the CPU gate')
            for _ in Chunks(e).run_chunk(ids, 0, len(ids), slot=e.slots[s]):
                pass
            s.tokens.extend(ids)
            part = e.net.parts(e.rows[e.chunk])[0]
            rows = e.net.all(*part.out(e.net.last))
            for start in range(0, len(ids), 32):
                line = empty_line(cards, rows.shape[-1], 32)
                move(cards, line, rows, start//32)
                words = cards.read(e.net.logits(line))
                ix = span[start:start+32]
                put(ix, np.concatenate([p.reshape(32, -1) for p in words], 1)[:len(ix)])

    def run(self, cases):
        if {'batch', 'greedy', 'repeat'}.intersection(cases):
            self.scores('batch', lambda put: self.steps(8, put))
        if 'serial' in cases:
            self.scores('serial', lambda put: self.steps(1, put))
        if 'wide' in cases:
            self.scores('wide', lambda put: self.steps(32, put))
        if 'reject' in cases:
            self.scores('reject', lambda put: self.steps(4, put, reject=(7, 29, 17)))
            accepted = self.latest
            # Change only the lookahead rows, hold program widths, slot
            # order, and the token history to be committed fixed.
            self.scores('poison', lambda put: self.steps(4, put, reject=(9001, 32000, 6001)))
            mismatch = int((accepted[0] != self.latest[0]).sum())
            changed = int((accepted[1] != self.latest[1]).any(1).sum())
            emit('rollback', mismatches=mismatch, different_logits=changed,
                 max_abs=np.abs(accepted[1]-self.latest[1]).max())
            self.check('rollback', all(np.array_equal(a, b) for a, b in zip(accepted, self.latest)))
        if 'greedy' in cases:
            greedy, steps = self.steps(8)
            mismatches = np.flatnonzero(greedy != self.previous[0])
            emit('greedy', steps=steps, mismatches=mismatches[:12], total=len(mismatches))
            self.check('greedy', not len(mismatches))
        if 'chunk' in cases:
            self.scores('chunk', self.chunks)
        if 'repeat' in cases:
            self.scores('repeat', lambda put: self.steps(8, put))
            self.check('repeat', self.last_same)

    def bench(self, steps, capture=None, route_steps=0):
        # A fixed continuation of real code. No wrong draft or accidental EOS
        # changes the inputs. Measured rows/s here are NOT generated tokens/s.
        from rapidtt.formats.mistral5 import Tokenizer
        tok = Tokenizer(Path(MACHINE.releases[ACTIVE['model']]))
        text = (Path(__file__).parents[2]/'tests/test_mistral5_speed.py').read_text()
        code = tok.encode(text, add_bos=True)
        e, s = self.e, self.seqs[0]
        for width in (1, 4, 8, 32):
            s.tokens.clear()
            count = min(steps, (min(16384, len(code))-512)//width)
            e.prefill([s], [code[:512]])

            def timed():
                outputs, latencies = [], []
                for i in range(count):
                    offset = 512+i*width
                    before = time.perf_counter()
                    outputs.extend(e.run([s], [code[offset:offset+width]], True))
                    latencies.append(1e3*(time.perf_counter()-before))
                return width*count, dict(steps=count, width=width, ms=np.mean(latencies), p50=np.median(latencies),
                                         p95=np.quantile(latencies, .95),
                                         output_hash=hashlib.sha256(np.asarray(outputs, '<u4').tobytes()).hexdigest())
            metrics(e, 'steps', timed)

        for n in e.chunk_rows:
            def prompt():
                s.tokens.clear()
                for _ in Chunks(e).run_chunk(code, 0, n, slot=e.slots[s]):
                    pass
                s.tokens.extend(code[:n])
                e.tail(s)
                e.end()
                return n, dict(next_token=e.last_ids[0])
            if n <= len(code):
                metrics(e, 'prefill', prompt)
        if capture:
            self.capture(code, route_steps or steps, capture)

    def decode(self, names, count, depths):
        """Greedy draft/verify microbenchmark. All committed tokens come from the main net."""
        from rapidtt.formats.mistral5 import EOS, Tokenizer
        from tests.client_speed import TEXTS
        tok = Tokenizer(Path(MACHINE.releases[ACTIVE['model']]))
        e, s = self.e, self.seqs[0]
        for name in names:
            prompt = tok.render_chat([dict(role='user', content=TEXTS[name])], reasoning_effort='low').ids
            for depth in depths:
                s.tokens.clear()
                e.prefill([s], [prompt[:-1]])
                first = e.run([s], [prompt[-1:]], True)[0]
                actual = e.drafts(1, depth)[2] if depth else 0

                def generate():
                    token, outputs, accepted = first, [], []
                    drafting = verifying = 0.
                    while len(outputs) < count and token != EOS:
                        a = time.perf_counter()
                        draft = e.draft_proposal(len(s.tokens), token, depth, slot=e.slots[s])
                        b = time.perf_counter()
                        ids = e.run([s], [[token, *draft]], True)
                        drafting += b-a
                        verifying += time.perf_counter()-b
                        take = next((i for i, (x, y) in enumerate(zip(draft, ids)) if x != y or y == EOS), len(draft))
                        del s.tokens[len(s.tokens)-len(draft)+take:]
                        accepted.append(take)
                        token = ids[take]
                        outputs.extend(ids[:take+1])
                    if not outputs:
                        raise RuntimeError('no output')
                    return len(outputs), dict(prompt=name, depth=depth, actual=actual, drafts_s=drafting, verifier_s=verifying,
                                              steps=len(accepted), tokens_step=np.mean(accepted)+1,
                                              accepted=np.bincount(accepted, minlength=depth+1),
                                              output_hash=hashlib.sha256(np.asarray(outputs[:count], '<u4').tobytes()).hexdigest())
                metrics(e, 'decode', generate)

    def capture(self, code, steps, path):
        """Routed IDs for cache replay. Read counters outside any timings."""
        e, s = self.e, self.seqs[0]
        s.tokens.clear()
        e.prefill([s], [code[:128]])
        homes, taken = e.net.homes, []
        e.drain()
        previous = homes.counts().copy()
        for token in code[128:128+steps]:
            e.run([s], [[token]], True)
            current = homes.counts().copy()
            delta = (current-previous)[:36]
            if (delta.sum(1) != 10).any() or delta.max() != 1:
                raise AssertionError('inconsistent router counters')
            taken.append(np.nonzero(delta)[1].reshape(36, 10))
            previous = current
        np.savez(path, routes=np.array(taken, '<u2'), units=homes.units, ids=code[128:128+steps])
        emit('capture', steps=len(taken))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('--pool', type=int, default=262144)
    p.add_argument('--cases', nargs='*', default='batch serial wide reject greedy chunk repeat'.split(),
                   choices='batch serial wide reject greedy chunk repeat'.split())
    p.add_argument('--bench', type=int, default=0, help='also time this many steps per width')
    p.add_argument('--capture', type=Path)
    p.add_argument('--dump', type=Path, help='prefix for device top IDs, selected logits and logsumexp')
    p.add_argument('--route-steps', type=int, default=0, help='more single-row routing samples outside the timed section')
    p.add_argument('--decode', type=int, default=0, help='also generate at least this many tokens per prompt and depth')
    p.add_argument('--prompts', nargs='+', default=['code', 'Japanese'])
    p.add_argument('--depths', type=int, nargs='+', default=[0, 1, 2, 3])
    p.add_argument('--bring-kib', type=int)
    args = p.parse_args()
    if not 0 <= min(args.depths) <= max(args.depths) <= 8 or not 0 <= args.decode <= 15000:
        p.error('depths must be in 0..8 and decode length in 0..15000')
    if (LAYOUT.ranks, LAYOUT.cards, ACTIVE['model']) != (1, 4, 'mistral-5-flash'):
        p.error('expected Flash, 1x4')
    with np.load(args.reference) as f:
        ref = dict(f)
    if args.bench < 0 or (args.capture and not args.bench):
        p.error('use --bench with a positive count to capture routes')
    weights = Weights(MACHINE.weights/ACTIVE['model']/ACTIVE['precision'], definition=1)
    if weights.about['revision'] != str(ref['revision']):
        p.error('reference revision does not match weights')
    emit('start', set=weights.folder.parent.parent.name, pool=args.pool, rows=len(ref['ids']))
    net = Mistral5.of(MODEL, block=max(MODEL.draft.depth, max(args.depths)),
                      brought=None if args.bring_kib is None else args.bring_kib << 10)
    with ExitStack() as stack:
        start = time.monotonic()
        cards = Cards(hosts=1, per_host=4, trace_bytes=net.trace_bytes, ring=net.ring)
        stack.callback(cards.close)
        e = StepEngine(cards, Alone(), net, weights, slots=8, pool_tokens=args.pool)
        stack.callback(e.close)
        h = e.net.homes
        emit('ready', elapsed=time.monotonic()-start, record=e.seconds, copies=h.copied(), rooms=h.rooms,
             spots=len(h.spots), distribution=dict(Counter(int(h.rooms[k]) for k, _, _ in h.spots)),
             near=h.near, readers=h.readers, embed_ram=bool(e.net.embed.host), min_chunk=Chunks(e).MIN_TOKENS,
             step_ms=e.step_ms['ids'], drafts={k[2]: sum(v.ms) for k, v in e.programs.items() if k[:2] == (1, 'draft')})
        gate = Gate(e, ref, args.dump)
        if args.cases:
            gate.run(args.cases)
        if args.bench:
            gate.bench(args.bench, args.capture, args.route_steps)
        if args.decode:
            gate.decode(args.prompts, args.decode, args.depths)
        if gate.failures:
            raise AssertionError(gate.failures)
    emit('done')


if __name__ == '__main__':
    main()
