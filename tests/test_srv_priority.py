"""The X-RapidTT-Priority header of the HTTP frontend: it overrides the body's priority field, validates as an
int32, and (with the engine's priority scheduling on) reorders the waiting queue, so a request that sets neither
is background. Offline unit checks run everywhere; the end-to-end check needs the official release."""
import unittest
from types import SimpleNamespace as NS

from rapidtt.engine_service import EngineRequest
from rapidtt.host_sampler import SamplingParams
from rapidtt.server import App
from rapidtt.server_protocol import APIError


def app():
    a = App.__new__(App)                  # _common needs only these two fields
    a.served, a.sampling = ['m'], {'temperature': 1.0}
    return a


def req(headers=None):
    return NS(headers={k.lower(): v for k, v in (headers or {}).items()})


class HeaderTests(unittest.TestCase):
    def test_header_sets_priority(self):
        c = app()._common(req({'X-RapidTT-Priority': '7'}), {'max_tokens': 5})
        self.assertEqual(c.priority, 7)

    def test_header_overrides_body(self):
        c = app()._common(req({'X-RapidTT-Priority': '7'}), {'max_tokens': 5, 'priority': 3})
        self.assertEqual(c.priority, 7)

    def test_body_without_header_is_unchanged(self):
        c = app()._common(req(), {'max_tokens': 5, 'priority': 3})
        self.assertEqual(c.priority, 3)
        c = app()._common(req(), {'max_tokens': 5})
        self.assertEqual(c.priority, 0)          # background, when priority scheduling is on

    def test_negative_and_large_values(self):
        c = app()._common(req({'X-RapidTT-Priority': '-4'}), {'max_tokens': 5})
        self.assertEqual(c.priority, -4)
        with self.assertRaises(APIError):
            app()._common(req({'X-RapidTT-Priority': str(1 << 31)}), {'max_tokens': 5})

    def test_malformed_header_is_a_400(self):
        for raw in ('abc', '1.5', ''):
            with self.subTest(raw=raw), self.assertRaises(APIError) as cm:
                app()._common(req({'X-RapidTT-Priority': raw}), {'max_tokens': 5})
            self.assertEqual(cm.exception.status, 400)

    def test_header_reaches_the_engine_request(self):
        """The priority rides in the wire header of the engine request, only when it is not the default."""
        base = dict(id='r', prompt=[1, 2], max_tokens=5, params=SamplingParams(temperature=0))
        self.assertNotIn('priority', EngineRequest(**base).header())
        self.assertEqual(EngineRequest(**base, priority=7).header()['priority'], 7)
        self.assertEqual(EngineRequest(**base, priority=-3).header()['priority'], -3)

    def test_short_non_thinking_chat_gets_priority_boost(self):
        short_chat = NS(thinking=False, ids=[1] * 3600)
        long_chat = NS(thinking=False, ids=[1] * 5000)
        short_think = NS(thinking=True, ids=[1] * 3600)
        self.assertEqual(App._chat_priority(0, short_chat), 1)
        self.assertEqual(App._chat_priority(10, short_chat), 11)
        self.assertEqual(App._chat_priority((1 << 31) - 1, short_chat), (1 << 31) - 1)
        self.assertEqual(App._chat_priority(10, long_chat), 10)
        self.assertEqual(App._chat_priority(10, short_think), 10)


class WaitingOrderTests(unittest.TestCase):
    """End to end over TCP: a high-priority request that arrives later runs before a waiting low-priority one.
    Needs the official release (LiveServer loads the tokenizer), so it skips where there is none."""

    def test_header_priority_reorders_the_waiting_queue(self):
        import threading
        import time
        from rapidtt.engine_service import MockBackend
        from tests.srv_harness import LiveServer

        seen = []
        prompts = {'a': [1, 2, 3], 'b': [4, 5, 6], 'c': [7, 8, 9]}
        labels = {tuple(p): label for label, p in prompts.items()}

        def responder(prompt, request):
            seen.append((labels[tuple(prompt)], request.priority))
            return [100 + i % 1000 for i in range(request.max_tokens + 1)]

        srv = LiveServer(MockBackend(responder, block_delay=0.05))
        try:
            results = {}

            def run(label, headers=None, max_tokens=100):
                results[label] = srv.request('POST', '/v1/completions',
                                             {'prompt': prompts[label], 'max_tokens': max_tokens, 'temperature': 0},
                                             headers=headers)[0]

            ta = threading.Thread(target=run, args=('a',))
            ta.start()
            time.sleep(0.3)                      # a is running now (100 tokens, 0.05 s a block)
            tb = threading.Thread(target=run, args=('b', None, 5))
            tc = threading.Thread(target=run, args=('c', {'X-RapidTT-Priority': '10'}, 5))
            tb.start(); tc.start()
            ta.join(); tb.join(); tc.join()
            self.assertEqual(results, {'a': 200, 'b': 200, 'c': 200})
            self.assertEqual([label for label, _ in seen], ['a', 'c', 'b'])   # c jumped the waiting b
            self.assertEqual(dict(seen), {'a': 0, 'b': 0, 'c': 10})
        finally:
            srv.close()


if __name__ == '__main__':
    unittest.main()
