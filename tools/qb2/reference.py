"""CPU oracle for the joined Mistral 5 Flash *standard* set.

Run all trunk blocks on fixed tokens, before the optional live/often transforms. This
uses FP32 products and independent equations, no device code or serving scheduler.
Only weights of one sublayer and the selected experts need be decoded at a time.
"""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from rapidtt.nn.weights import Weights, TILE_BYTES

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'config/models/mistral-5-flash.json'
FORMATS = {'mxfp4': -4, 'bfp4': 4, 'bfp8': 8, 'bf16': 16, 'fp32': 32}


class Decoder:
    def __init__(self, library=ROOT/'build/qb2-unpack.so'):
        self.unpack = ct.CDLL(str(library.resolve())).qb2_unpack
        self.unpack.argtypes = ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p
        self.unpack.restype = None

    def __call__(self, tiles, fmt):
        a = np.ascontiguousarray(tiles)
        r, c, size = a.shape
        if a.dtype != np.uint8 or size != TILE_BYTES[fmt] or not r or not c:
            raise ValueError(f'bad {fmt} tile array {a.shape}, {a.dtype}')
        turned = fmt == 'mxfp4'
        x = np.empty((32*c, 32*r) if turned else (32*r, 32*c), np.float32)
        self.unpack(a.ctypes.data, r, c, FORMATS[fmt], x.ctypes.data)
        return x.T if turned else x


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def unit(x):
    return x / np.sqrt((x*x).sum(-1, keepdims=True) + 1e-6)


def rms(x, eps):
    return x / np.sqrt((x*x).mean(-1, keepdims=True) + eps)


def select(logits, count):
    # Deterministic tie breaking, lower indices first.
    return np.argsort(-logits, axis=-1, kind='stable')[..., :count]


class Reference:
    """One teacher-forced pass, beginning each sequence from an empty state."""
    def __init__(self, weights, params, pool, decoder, profile=False):
        self.w, self.p, self.pool, self.decode = weights, params, pool, decoder
        self.blocks = re.findall(r'[M*][-E]?', params['hybrid_layer_pattern'])
        self.eps, self.clamp = params['norm_eps'], params['squared_relu_tanh_clamp_scale']
        self.routes, self.active = {}, {} if profile else None
        if ''.join(self.blocks) != params['hybrid_layer_pattern'] or self.w.about.get('share'):
            raise ValueError('expected the complete joined set')
        if params['n_kv_heads'] != 1 or params['nope'] != 'nope' or params['moe']['router_bias_space'] != 'logit':
            raise ValueError('requires the Flash attention and routing configuration')

    def val(self, name):
        r, c = self.w.shape(name)
        return self.decode(self.w.tiles(name), self.w.format(name))[:r, :c]

    def norm(self, x, name):
        return rms(x, self.eps)*self.val(name)[0]

    def linear(self, x, name):
        # Split by outputs so even the 262144 word head fits in an ordinary CPU.
        t, fmt = self.w.tiles(name), self.w.format(name)
        r, c = self.w.shape(name)
        y = np.empty((len(x), c), 'f')

        def stripe(start):
            width = min(1024, c-start)
            matrix = self.decode(t[:, start//32:(start+width+31)//32], fmt)
            y[:, start:start+width] = x @ matrix[:r, :width]
        list(self.pool.map(stripe, range(0, c, 1024)))
        return y

    def embed(self, tokens):
        t, fmt = self.w.tiles('embed'), self.w.format('embed')
        out = np.empty((len(tokens), self.p['dim']), 'f')
        for tile in np.unique(tokens//32):
            rows = np.flatnonzero(tokens//32 == tile)
            out[rows] = self.decode(t[tile:tile+1], fmt)[tokens[rows] % 32, :self.p['dim']]
        return out

    def delta(self, x, name, cuts):
        g = self.p['gdp']
        h, u, dk, dv = g['n_v_heads'], g['num_householder'], g['qk_head_dim'], g['v_head_dim']
        taps = self.val(name+'taps')
        raw = np.concatenate([self.linear(x, name+what) for what in 'qkv'], 1)
        mixed = np.zeros_like(raw)
        for rows in cuts:
            for lag, tap in enumerate(taps[::-1]):
                if rows.stop - rows.start > lag:
                    mixed[rows.start+lag:rows.stop] += raw[rows.start:rows.stop-lag] * tap
        mixed *= sigmoid(mixed)
        q, k, v = np.split(mixed, [h*dk, h*dk*(u+1)], 1)
        q = unit(q.reshape(-1, h, dk))
        k = unit(k.reshape(-1, h, u, dk))
        v = v.reshape(-1, h, u, dv)
        a, b = self.val(name+'decay')
        decay = -np.exp(a)*np.logaddexp(0, self.linear(x, name+'a')+b)
        stay = np.exp(np.maximum(decay, g['decay']['lower_bound']))
        strength = sigmoid(self.linear(x, name+'b')).reshape(-1, h, u)
        out = np.empty((len(x), h, dv), 'f')
        for rows in cuts:
            state = np.zeros((h, dv, dk), 'f')
            for i in range(rows.start, rows.stop):
                state *= stay[i, :, None, None]
                for j in range(u):
                    key = k[i, :, j]
                    delta = v[i, :, j] - np.einsum('hvk,hk->hv', state, key)
                    state += (strength[i, :, j, None]*delta)[:, :, None]*key[:, None, :]
                out[i] = np.einsum('hvk,hk->hv', state, q[i])/math.sqrt(dk)
        gate = self.linear(x, name+'z')
        out *= (gate*sigmoid(gate)).reshape(out.shape)
        y = rms(out, self.eps).reshape(len(x), -1)*self.val(name+'norm')[0]
        return self.linear(y, name+'out')

    def attention(self, x, name, cuts):
        dsa, h, d = self.p['dsa'], self.p['n_heads'], self.p['head_dim']
        q = self.linear(x, name+'q').reshape(-1, h, d)
        k, v = np.split(self.linear(x, name+'kv'), 2, 1)
        out, top = np.empty_like(q), dsa['topk']

        if max(part.stop-part.start for part in cuts) > top:
            def norm(z, which):
                scale, bias = self.val(name+which+'_norm')
                return rms(z-z.mean(1, keepdims=True), dsa['norm_eps'])*scale+bias
            index = norm(self.linear(x, name+'ik'), 'ik')
            iq = self.linear(norm(x, 'iq'), name+'iq').reshape(len(x), dsa['n_heads'], -1)
            share = self.linear(x, name+'share')/math.sqrt(dsa['n_heads']*dsa['head_dim'])
        for rows in cuts:
            for i in range(rows.start, rows.stop):
                wanted = slice(rows.start, i+1)
                if i+1-rows.start > top:
                    scores = share[i] @ np.maximum(0, iq[i] @ index[wanted].T)
                    wanted = rows.start + np.sort(select(scores, top))
                logits = (q[i] @ k[wanted].T)/math.sqrt(d)
                probs = np.exp(logits-logits.max(1, keepdims=True))
                out[i] = (probs/probs.sum(1, keepdims=True)) @ v[wanted]
        return self.linear(out.reshape(len(x), -1), name+'out')

    def relu2(self, x):
        return np.square(self.clamp*np.tanh(np.maximum(0, x)/self.clamp))

    def feed(self, x, name):
        return self.linear(self.relu2(self.linear(x, name+'up')), name+'down')

    def moe(self, z, name):
        m = self.p['moe']
        latent, inner = m['expert_latent_dim'], m['expert_hidden_dim']
        logits = self.linear(z, name+'router')
        ids = select(logits+self.val(name+'bias')[0], m['num_experts_per_tok'])
        self.routes[name[:-1]] = ids.astype('<u2')
        share = sigmoid(np.take_along_axis(logits, ids, 1))
        share *= m['routed_scale']/share.sum(1, keepdims=True)
        x = self.linear(z, name+'into')
        up, down = self.w.tiles(name+'up'), self.w.tiles(name+'down')
        up_format, down_format = self.w.format(name+'up'), self.w.format(name+'down')
        if latent%32 or inner%32:
            raise ValueError('expert shapes must be multiples of 32')
        profile = self.active is not None
        if profile:
            counts = self.active[name[:-1]] = np.zeros((m['num_experts'], inner), np.uint32)

        def one(e):
            rows, idx = np.nonzero(ids == e)
            w1 = self.decode(up[e*(latent//32):(e+1)*(latent//32)], up_format)
            mid = self.relu2(x[rows] @ w1)
            del w1
            if profile:
                counts[e] = np.count_nonzero(mid, axis=0)
            w2 = self.decode(down[e*(inner//32):(e+1)*(inner//32)], down_format)
            return rows, (mid @ w2)*share[rows, idx, None]
        out = np.zeros_like(x)
        for rows, y in self.pool.map(one, np.unique(ids).tolist()):
            out[rows] += y
        self.w.forget(name+'up')
        return self.linear(self.norm(out, name+'norm'), name+'outof')

    def block(self, streams, i, cuts):
        layer = f'layers.{i}.'
        shares = self.val(layer+'streams')
        kind = self.blocks[i]

        def read(index, name):
            return self.norm(np.einsum('s,srd->rd', shares[index], streams), layer+name+'_norm')

        def add(index, y):
            streams[:] = streams * shares[index, :, None, None] + y * shares[index+1, :, None, None]

        x = read(0, 'mixer')
        if kind.endswith('E'):
            z = read(1, 'mlp')
        mix = self.delta if kind[0] == 'M' else self.attention
        add(3, mix(x, layer+'mixer.', cuts))
        if len(kind) == 2:
            x = read(2, 'ffn')
            if kind[1] == 'E':
                add(5, self.feed(x, layer+'shared.') + self.moe(z, layer+'mlp.'))
            else:
                add(5, self.feed(x, layer+'dense.'))
        self.w.forget(layer+'streams')
        if not np.isfinite(streams).all():
            raise ArithmeticError(f'nonfinite value after block {i}')

    def trunk(self, tokens, ends, report=lambda *args: None):
        if len(tokens) != ends[-1] or np.any(np.diff([0, *ends]) <= 0):
            raise ValueError('expected consecutive, non-empty sequences')
        if not np.issubdtype(tokens.dtype, np.integer) or tokens.min() < 0 or tokens.max() >= self.p['vocab_size']:
            raise ValueError('bad token id')
        cuts = [slice(int(a), int(b)) for a, b in zip([0, *ends], ends)]
        streams = np.stack([self.embed(tokens)]*3)
        for i in range(len(self.blocks)):
            self.block(streams, i, cuts)
            report(i, streams)
        return self.norm(np.einsum('s,srd->rd', self.val('read')[0], streams), 'norm')


def summarize(logits, keep=64):
    if not np.isfinite(logits).all():
        raise ArithmeticError('nonfinite logits')
    top = np.argpartition(-logits, keep-1, 1)[:, :keep]
    take = np.take_along_axis(logits, top, 1)
    order = np.argsort(-take, axis=1)
    peak = logits.max(1)
    return dict(top=np.take_along_axis(top, order, 1), logits=np.take_along_axis(take, order, 1),
                logsumexp=peak+np.log(np.exp(logits-peak[:, None]).sum(1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='joined mistral-5-flash/standard set')
    p.add_argument('output', type=Path)
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--input', type=Path, help='npz of ids, ends, or a JSON list of strings')
    p.add_argument('--limit', type=int, default=128, help='per text, for string inputs')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--profile', type=Path, help='write raw active-neuron counts for calibration')
    args = p.parse_args()
    weights = Weights(args.folder, 1)
    params = json.loads(args.config.read_text())
    if args.input and args.input.suffix == '.npz':
        with np.load(args.input) as data:
            ids, ends = data['ids'], data['ends']
    else:
        from rapidtt.formats.mistral5 import Tokenizer
        tokenizer = Tokenizer(args.folder.parents[1]/'releases/mistral-5-flash')
        texts = json.loads((args.input or Path(__file__).with_name('texts.json')).read_text())
        tokens = [tokenizer.encode(text, add_bos=True)[:args.limit] for text in texts]
        ids, ends = np.concatenate(tokens), np.cumsum(list(map(len, tokens)))
    start = time.monotonic()

    def report(i, streams):
        print(f'block {i:2}   rms {np.sqrt(np.mean(streams**2)):.5f}   {time.monotonic()-start:.1f} s', flush=True)

    print(f'CPU reference, {len(ids)} rows, {len(ends)} sequences, {args.threads} workers', flush=True)
    with ThreadPoolExecutor(args.threads) as pool:
        model = Reference(weights, params, pool, Decoder(), args.profile is not None)
        x = model.trunk(ids, ends, report)
        summary = [summarize(model.linear(x[i:i+128], 'head')) for i in range(0, len(x), 128)]
        output = {k: np.concatenate([s[k] for s in summary]) for k in summary[0]}
    routes = np.stack(list(model.routes.values()))
    if args.profile:
        np.savez_compressed(args.profile, **model.active)
    with args.output.with_suffix('.partial').open('wb') as f:
        np.savez(f, ids=ids, ends=ends, routes=routes, revision=weights.about.get('revision', 'toy'),
                 hidden=x, **output)
    os.replace(f.name, args.output)
    print(f'Wrote {args.output} in {time.monotonic()-start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
