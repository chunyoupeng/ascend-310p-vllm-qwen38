"""Three-host synthetic causal KV wave. Measures TCP waits, NOT model TTFT.

Run C, B, A in that order with the same --hosts A B C (private IPv4s).
A sends B two distinct KV heads. B sends C its own KV and forwards A's
full-attention pages. SWA needs only the last 2048 preceding positions.
Sleeps model local compute; no weights, model inputs or device transfers.
"""

import argparse
import asyncio
from ipaddress import IPv4Address
import json
from time import perf_counter


KV_BYTES = 2 * 128 * 2 * 2  # heads x head_dim x K,V x FP16
PAGE = 128 * KV_BYTES


def plan(sizes, role, prefill, global_s, scale):
    """Split non-global time by length, global proxy by causal query/key pairs."""
    left = sum(sizes[:role])
    rows = sizes[role]
    n = sum(sizes)
    base = (prefill - global_s) * rows / n / 52
    full = global_s * rows * (2 * left + rows + 1) / (n * (n + 1)) / 13
    for i in range(52):
        is_global = i % 4 == 3
        yield (rows if is_global else 2048) * KV_BYTES, scale * base * .12, scale * (
            base * .88 + (full if is_global else 0))


async def replay(args, rank, upstream, downstream):
    # Reverse barrier lets C measure the whole critical path. No clock sync.
    if downstream:
        if await downstream[0].readexactly(1) != b'R':
            raise ValueError('invalid barrier')
    start = perf_counter()
    if upstream:
        upstream[1].write(b'R')
        await upstream[1].drain()
    local = list(plan(args.rows, rank, args.prefill, args.global_s, args.scale[rank]))
    payload = memoryview(bytes(max(x[0] for x in local)))
    pending = asyncio.Queue()
    arrivals = [asyncio.Event() for _ in local]
    received = 0
    sent = 0

    async def sender():
        nonlocal sent
        while (block := await pending.get()) is not None:
            downstream[1].write(block)
            await downstream[1].drain()
            sent += len(block)

    async def receiver():
        nonlocal received
        for i in range(52):
            size = (sum(args.rows[:rank]) if i % 4 == 3 else 2048) * KV_BYTES
            for off in range(0, size, PAGE):
                block = await upstream[0].readexactly(min(PAGE, size - off))
                received += len(block)
                if downstream and i % 4 == 3:
                    pending.put_nowait(block)
            arrivals[i].set()
            # Never let the next layer overtake B's own KV for this layer.
            if downstream:
                await local_sent[i].wait()

    local_sent = [asyncio.Event() for _ in local]
    send = asyncio.create_task(sender()) if downstream else None
    recv = asyncio.create_task(receiver()) if upstream else None
    waits = []
    for i, (size, before, after) in enumerate(local):
        await asyncio.sleep(before)
        if downstream:
            pending.put_nowait(payload[:size])
            local_sent[i].set()
        t = perf_counter()
        if recv:
            await arrivals[i].wait()
        waits.append(perf_counter() - t)
        await asyncio.sleep(after)
    compute_end = perf_counter() - start
    if recv:
        await recv
    if send:
        pending.put_nowait(None)
        await send
    return dict(role='ABC'[rank], compute_model_s=sum(x + y for _, x, y in local),
                wait_s=sum(waits), global_wait_s=sum(waits[3::4]),
                local_finish_s=compute_end, drained_s=perf_counter() - start,
                sent_bytes=sent, received_bytes=received, layer_wait_s=waits)


async def run(args):
    rank = 'ABC'.index(args.role)
    host = args.hosts[rank]
    incoming = asyncio.get_running_loop().create_future()

    def accept(reader, writer):
        if writer.get_extra_info('peername')[0] != args.hosts[rank - 1] or incoming.done():
            writer.close()
        else:
            incoming.set_result((reader, writer))

    server = await asyncio.start_server(accept, host, args.port) if rank else None
    downstream = None
    if rank < 2:
        for attempt in range(40):
            try:
                downstream = await asyncio.open_connection(args.hosts[rank + 1], args.port,
                                                           local_addr=(host, 0))
                break
            except ConnectionRefusedError:
                if attempt == 39:
                    raise
                await asyncio.sleep(.25)
    upstream = await incoming if rank else None
    if server:
        server.close()
        await server.wait_closed()
    samples = [await replay(args, rank, upstream, downstream) for _ in range(args.rounds)]
    for peer in (upstream, downstream):
        if peer:
            peer[1].close()
            await peer[1].wait_closed()
    print(json.dumps(dict(scope='synthetic TCP, modeled compute, no NPU, no decode',
                          rows=args.rows, scale=args.scale, prefill_s=args.prefill,
                          global_proxy_s=args.global_s, samples=samples)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=list('ABC'))
    p.add_argument('--hosts', required=True, nargs=3)
    p.add_argument('--port', type=int, default=18164)
    p.add_argument('--rows', type=int, nargs=3, default=[7680, 6656, 5664])
    p.add_argument('--prefill', type=float, default=11.797)
    p.add_argument('--global-s', type=float, default=1.737)
    p.add_argument('--scale', type=float, nargs=3, default=[1, 1, 1])
    p.add_argument('--rounds', type=int, default=3)
    args = p.parse_args()
    if not all(IPv4Address(h).is_private and not IPv4Address(h).is_unspecified for h in args.hosts):
        p.error('use explicit private addresses')
    if (sum(args.rows) != 20000 or min(args.rows) < 2048 or any(r % 128 for r in args.rows[:2])
            or not 0 < args.global_s < args.prefill or min(args.scale) < 0 or not 1 <= args.rounds <= 5):
        p.error('invalid partition, timings or round count')
    asyncio.run(asyncio.wait_for(run(args), timeout=90))


if __name__ == '__main__':
    main()
