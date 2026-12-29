"""Priority scheduling of the continuous-batching engine loop (rapidtt.batch_driver, --priority-scheduling):
a higher-priority request prefills ahead of the waiting queue, suspends lower-priority decodes when the batch
is full, and resumes ahead of them; with the flag off, nothing changes. Every request still produces exactly
the tokens (and finish) it produces alone."""
import time
import unittest

from tests.srv_batch_ranks import BatchRanks
from tests.test_batch_driver import alone, greedy, prompt

POOL = 1 << 20


def prio(rid, n, p):
    h = greedy(rid, n)
    h['priority'] = p
    return h


def starts(ranks):
    """The rids in the order their 'start' events were emitted on rank 1."""
    return [e['id'] for e in ranks.events(rank=1) if e['ev'] == 'start']


class PriorityTests(unittest.TestCase):
    def test_prefill_jumps_the_queue_without_preemption(self):
        """Waiting requests are admitted highest priority first, even against arrival order."""
        reqs = [(prio('l1', 200, 10), prompt(40, 6)), (prio('l2', 200, 10), prompt(41, 6)),
                (prio('m', 50, 5), prompt(42, 6)), (prio('h', 50, 7), prompt(43, 6))]
        ref = alone(reqs, pool_tokens=POOL, step_delay=0.002)
        ranks = BatchRanks(max_batch=2, eos=False, step_delay=0.002, pool_tokens=POOL, priority_scheduling=True)
        ranks.wait_barrier(1)
        ranks.barrier_send(*reqs[0])
        ranks.fifo_send(*reqs[1])
        time.sleep(0.05)                    # both slots busy with priority 10
        ranks.fifo_send(*reqs[2])           # m arrives first ...
        ranks.fifo_send(*reqs[3])           # ... but h outranks it
        ranks.wait_done([h['id'] for h, _ in reqs])
        order = starts(ranks)
        self.assertEqual(order, ['l1', 'l2', 'h', 'm'])     # h jumps ahead of m
        self.assertEqual(ranks.r[0].driver.preemptions, 0)  # nothing lower priority was running
        self.assertEqual(ranks.r[1].driver.preemptions, 0)
        for rid, (tokens, _, done) in ((h['id'], ref[h['id']]) for h, _ in reqs):
            with self.subTest(rid=rid):
                self.assertEqual(ranks.tokens(rid), tokens)
                self.assertEqual(ranks.done(rid)['finish'], done['finish'])
        ranks.wait_barrier(2)
        ranks.shutdown(2)

    def test_full_batch_preempts_lower_priority_and_resumes_it(self):
        """A higher-priority arrival suspends the lowest-priority decode; the suspended request resumes after."""
        reqs = [(prio('l1', 1000, 0), prompt(50, 6)), (prio('l2', 1000, 0), prompt(51, 6)),
                (prio('h', 50, 10), prompt(52, 6)), (prio('m', 50, 5), prompt(53, 6))]
        ref = alone(reqs, pool_tokens=POOL, step_delay=0.002)
        ranks = BatchRanks(max_batch=2, eos=False, step_delay=0.002, pool_tokens=POOL, priority_scheduling=True)
        ranks.wait_barrier(1)
        ranks.barrier_send(*reqs[0])
        ranks.fifo_send(*reqs[1])
        time.sleep(0.05)                    # l1 and l2 decode, the batch is full
        ranks.fifo_send(*reqs[2])           # h suspends one of them ...
        time.sleep(0.1)
        ranks.fifo_send(*reqs[3])           # ... and m suspends the other
        ranks.wait_done([h['id'] for h, _ in reqs])
        order = starts(ranks)
        self.assertEqual(order, ['l1', 'l2', 'h', 'm'])
        events = ranks.events(rank=1)
        at = {e['id']: i for i, e in enumerate(events) if e['ev'] in ('start', 'done')}
        for rid in ('h', 'm'):
            self.assertLess(at[rid], at['l1'])          # both started while the l's were still running
            self.assertLess(at[rid], at['l2'])
        self.assertGreaterEqual(ranks.r[0].driver.preemptions, 2)
        self.assertGreaterEqual(ranks.r[1].driver.preemptions, 2)
        for h, _ in reqs:
            rid = h['id']
            with self.subTest(rid=rid):
                tokens, _, done = ref[rid]
                self.assertEqual(ranks.tokens(rid), tokens)
                self.assertEqual(ranks.done(rid)['finish'], done['finish'])
                self.assertEqual(ranks.done(rid)['n'], done['n'])
        ranks.wait_barrier(2)
        ranks.shutdown(2)

    def test_equal_priority_never_preempts(self):
        """Strict priority: only a strictly lower priority is suspended; a tier waits its turn."""
        reqs = [(prio('l1', 200, 5), prompt(60, 6)), (prio('h', 50, 5), prompt(61, 6))]
        ref = alone(reqs, pool_tokens=POOL, step_delay=0.002)
        ranks = BatchRanks(max_batch=1, eos=False, step_delay=0.002, pool_tokens=POOL, priority_scheduling=True)
        ranks.wait_barrier(1)
        ranks.barrier_send(*reqs[0])
        time.sleep(0.05)
        ranks.fifo_send(*reqs[1])
        ranks.wait_done([h['id'] for h, _ in reqs])
        self.assertEqual(starts(ranks), ['l1', 'h'])
        self.assertEqual(ranks.r[0].driver.preemptions, 0)
        self.assertEqual(ranks.r[1].driver.preemptions, 0)
        for h, _ in reqs:
            rid = h['id']
            with self.subTest(rid=rid):
                tokens, _, done = ref[rid]
                self.assertEqual(ranks.tokens(rid), tokens)
                self.assertEqual(ranks.done(rid)['finish'], done['finish'])
        ranks.wait_barrier(2)
        ranks.shutdown(2)

    def test_off_means_arrival_order(self):
        """Without --priority-scheduling the same requests run exactly as before: FIFO, no suspension."""
        reqs = [(prio('l1', 200, 0), prompt(70, 6)), (prio('l2', 200, 0), prompt(71, 6)),
                (prio('m', 50, 5), prompt(72, 6)), (prio('h', 50, 10), prompt(73, 6))]
        ref = alone(reqs, pool_tokens=POOL, step_delay=0.002)
        ranks = BatchRanks(max_batch=2, eos=False, step_delay=0.002, pool_tokens=POOL)
        ranks.wait_barrier(1)
        ranks.barrier_send(*reqs[0])
        ranks.fifo_send(*reqs[1])
        time.sleep(0.05)
        ranks.fifo_send(*reqs[2])
        ranks.fifo_send(*reqs[3])
        ranks.wait_done([h['id'] for h, _ in reqs])
        self.assertEqual(starts(ranks), ['l1', 'l2', 'm', 'h'])   # arrival order, priority ignored
        self.assertEqual(ranks.r[0].driver.preemptions, 0)
        self.assertEqual(ranks.r[1].driver.preemptions, 0)
        for h, _ in reqs:
            rid = h['id']
            with self.subTest(rid=rid):
                tokens, _, done = ref[rid]
                self.assertEqual(ranks.tokens(rid), tokens)
                self.assertEqual(ranks.done(rid)['finish'], done['finish'])
        ranks.wait_barrier(2)
        ranks.shutdown(2)


if __name__ == '__main__':
    unittest.main()
