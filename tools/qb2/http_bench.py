"""Run an isolated Flash server, time complete streamed answers and shut it down.

Decode rate uses the same window as tests.client_speed.turn. Also report
end-to-end latency, true generated token counts, TTFT and verifier statistics.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import time

from tests.client_speed import Server, TEXTS


def emit(test, **values):
    print('QB2', json.dumps(dict(test=test, **values), allow_nan=False), flush=True)


def counts(s):
    c = s.connect()
    try:
        c.request('GET', '/metrics', headers=s.head)
        response = c.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        data = dict(re.findall(r'^\w+:(spec_draft_proposed_tokens_total|spec_draft_accepted_tokens_total|spec_verify_steps_total)(?:{[^}]*})? (\S+)',
                               response.read().decode(), re.M))
    finally:
        c.close()
    return [int(float(data.get(n+'_total', 0))) for n in ('spec_draft_proposed_tokens', 'spec_draft_accepted_tokens', 'spec_verify_steps')]


@contextmanager
def running(command, port, sampled):
    url = f'http://127.0.0.1:{port}'
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('127.0.0.1', port))
    start = time.monotonic()
    p = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    try:
        while p.poll() is None:
            try:
                check = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                check.request('GET', '/ready', headers={'Authorization': 'Bearer '+os.getenv('RAPIDTT_API_KEY', '')})
                reply = check.getresponse()
                if reply.status == 200 and json.loads(reply.read()).get('ready'):
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                check.close()
            if time.monotonic()-start > 1200:
                raise TimeoutError('no server')
            time.sleep(.25)
        else:
            raise RuntimeError(f'server exited at launch, status {p.returncode}')
        client = Server(url, os.getenv('RAPIDTT_API_KEY', ''), sampled)
        emit('serving', model=client.model, seconds=time.monotonic()-start)
        yield client
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
        p.wait(timeout=240)
        emit('closed', status=p.returncode)


def answer(s, question, limit):
    """SSE terminal marker, usage and finish reason are mandatory."""
    body = dict(s.options, model=s.model, messages=[dict(role='user', content=question)], max_tokens=limit,
                reasoning_effort='low', stream=True, stream_options=dict(include_usage=True))
    c, at, text, reason, usage = s.connect(), [], [], None, None
    start = time.monotonic()
    try:
        c.request('POST', '/v1/chat/completions', json.dumps(body), s.head)
        reply = c.getresponse()
        if reply.status != 200:
            raise RuntimeError(f'{reply.status}: {reply.read()[:500]}')
        for line in reply:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                break
            event = json.loads(line[6:])
            if 'error' in event:
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices', ()):
                reason = choice.get('finish_reason') or reason
                delta = choice.get('delta', {})
                value = (delta.get('reasoning_content') or '')+(delta.get('content') or '')
                if value:
                    text.append(value)
                    at.append(time.monotonic())
        else:
            raise EOFError('missing SSE terminator')
        elapsed = time.monotonic()-start
    finally:
        c.close()
    if reason not in ('stop', 'length') or not usage or len(at) < 3:
        raise RuntimeError((reason, usage, len(at)))
    # Exactly the interval used by RapidTT's HTTP speed client for a single user.
    tokens, duration = s.tokens(''.join(text[2:])), at[-1]-at[1]
    gaps = [a-b for a, b in zip(at[1:], at)]
    return dict(tokens=tokens, seconds=duration, tps=tokens/duration, ttft=at[0]-start, e2e=elapsed,
                events=len(at), p95_gap=statistics.quantiles(gaps, n=20, method='inclusive')[-1], longest_gap=max(gaps),
                finish=reason, usage=usage, output_hash=hashlib.sha256(''.join(text).encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--prompts', nargs='+', choices=list(TEXTS), default=['code', 'Japanese'])
    p.add_argument('--sampled', action='store_true')
    p.add_argument('--limit', type=int, default=8192)
    p.add_argument('--port', type=int, default=18051)
    p.add_argument('server', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not args.server or args.server[0] != '--' or len(args.server) < 2 or args.rounds < 1 or args.limit < 3:
        p.error('expected -- SERVER ARGS... and positive rounds, limit >= 3')
    emit('http', prompts=args.prompts, rounds=args.rounds, limit=args.limit, sampled=args.sampled)
    with running(args.server[1:], args.port, args.sampled) as client:
        for i in range(args.rounds):
            rates = []
            for name in args.prompts:
                before = counts(client)
                result = answer(client, TEXTS[name], args.limit)
                proposed, accepted, steps = (a-b for a, b in zip(counts(client), before))
                emit('answer', trial=i, name=name, proposed=proposed, accepted=accepted, verify=steps, **result)
                rates.append(result['tps'])
            emit('mean', trial=i, tps=statistics.mean(rates))


if __name__ == '__main__':
    main()
