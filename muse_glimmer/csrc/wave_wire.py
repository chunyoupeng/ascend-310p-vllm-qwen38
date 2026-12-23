"""One synthetic 52-layer KV wave, not a serving protocol.

All twelve ranks construct, exchange 0..51 and close concurrently. Only a
successful close on *all* ranks validates the run. Supply a fresh random key
(read separately from a protected file) and a unique public ASCII session per
run. Bind specific RFC1918 IPv4s: LAN ports base and base+1; localhost fanout
base+2..5. For tests only, three identical loopback hosts also use base+6..7.

No torch dependency. Every buffer must be C contiguous; keep outgoing *and*
filled incoming buffers alive, immutable and disjoint through close (the latter
can still be in use for forwarding). The caller handles any DMA fences.
"""

from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import hmac
from ipaddress import IPv4Address, IPv4Network
import math
import os
from queue import SimpleQueue
import socket
import ssl
import struct
import subprocess
from threading import Event, Thread
from time import monotonic, sleep


_FRAME = struct.Struct('!BcI')  # layer, original source, payload length
_PRIVATE = tuple(map(IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
_LOCAL = '127.0.0.1'


def _remaining(deadline):
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError('KV wave deadline exceeded')
    return left


def _read_into(sock, buf, deadline):
    while buf:
        sock.settimeout(_remaining(deadline))
        n = sock.recv_into(buf)
        if not n:
            raise EOFError('incomplete KV wave stream')
        buf = buf[n:]


def _read(sock, size, deadline):
    buf = bytearray(size)
    _read_into(sock, memoryview(buf), deadline)
    return bytes(buf)


def _write(sock, data, deadline):
    sock.settimeout(_remaining(deadline))
    sock.sendall(data)


@lru_cache(maxsize=1)
def _server_tls():
    # A temporary per-process certificate. Feed both OpenSSL and load_cert_chain
    # through pipes, never writing the private key to a filesystem. The session
    # authentication key is NOT used to generate the certificate.
    pem = subprocess.run(
        ['/usr/bin/openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt',
         'ec_paramgen_curve:prime256v1', '-nodes', '-days', '1', '-subj',
         '/CN=WaveWire', '-keyout', '/dev/stdout', '-out', '/dev/stdout'],
        capture_output=True, check=True, timeout=5).stdout
    cert = ssl.PEM_cert_to_DER_cert(pem[pem.index(b'-----BEGIN CERTIFICATE-----'):].decode('ascii'))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.num_tickets = 0
    with ExitStack() as stack:
        paths = []
        for _ in range(2):
            reader, writer = os.pipe()
            stack.callback(os.close, reader)
            with os.fdopen(writer, 'wb') as out:
                if len(pem) > 4096:
                    raise ValueError('unexpected certificate size')
                out.write(pem)
            paths.append(f'/dev/fd/{reader}')
        ctx.load_cert_chain(*paths)
    return ctx, sha256(cert).digest()


def _secure(raw, server, route, key, deadline):
    """Authenticate *before* sending any KV bytes, including on loopback.

    Self-signed TLS 1.3, mutually authenticated with the per-run random secret.
    Bind both HMACs to the actual TLS certificate fingerprint, two fresh
    challenges and the agreed route. No public CA or host clock is needed.
    """
    if server:
        ctx, fingerprint = _server_tls()
    else:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # certificate authenticated by HMAC below
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    raw.settimeout(_remaining(deadline))
    sock = ctx.wrap_socket(raw, server_side=server)
    try:
        nonce = os.urandom(32)
        if server:
            _write(sock, nonce, deadline)
            reply = _read(sock, 64, deadline)
            transcript = route + fingerprint + nonce + reply[:32]
            if not hmac.compare_digest(reply[32:], hmac.digest(key, b'C' + transcript, 'sha256')):
                raise PermissionError('KV wave client authentication failed')
            _write(sock, hmac.digest(key, b'S' + transcript, 'sha256'), deadline)
        else:
            fingerprint = sha256(sock.getpeercert(binary_form=True)).digest()
            transcript = route + fingerprint + _read(sock, 32, deadline) + nonce
            _write(sock, nonce + hmac.digest(key, b'C' + transcript, 'sha256'), deadline)
            if not hmac.compare_digest(_read(sock, 32, deadline),
                                       hmac.digest(key, b'S' + transcript, 'sha256')):
                raise PermissionError('KV wave server authentication failed')
        return sock
    except BaseException:
        sock.close()
        raise


def _link(src, dst, port, route, key, server, deadline):
    if server:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((dst, port))
            listener.listen(1)
            listener.settimeout(_remaining(deadline))
            raw, peer = listener.accept()
        with raw:
            if peer[0] != src:
                raise PermissionError('unexpected KV wave peer')
            return _secure(raw, True, route, key, deadline)
    while True:
        with socket.socket() as raw:
            raw.bind((src, 0))
            raw.settimeout(_remaining(deadline))
            try:
                raw.connect((dst, port))
            except ConnectionRefusedError:  # allow any startup order
                sleep(min(.05, _remaining(deadline)))
                continue
            return _secure(raw, False, route, key, deadline)


def _view(buf, nbytes, writable):
    if (not isinstance(buf, memoryview) or not buf.c_contiguous or buf.nbytes != nbytes
            or (writable and buf.readonly)):
        raise ValueError('invalid KV wave buffer: check length, contiguity and writability')
    return buf.cast('B')


class WaveWire:
    """Single caller per rank. exchange waits only for this layer's incoming KV."""

    def __init__(self, role: str, rank: int, hosts: tuple[str, str, str], port: int,
                 session: str, key: bytes, rows: tuple[int, int, int], timeout: float = 12):
        if role not in ('A', 'B', 'C') or type(rank) is not int or rank not in range(4):
            raise ValueError('invalid KV wave role/rank')
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError('supply at least 32 random secret bytes')
        if not (isinstance(session, str) and 1 <= len(session) <= 128
                and session.isascii() and session.isprintable()):
            raise ValueError('expected a printable ASCII session id')
        if (len(rows) != 3 or any(type(n) is not int or n < 1 for n in rows)
                or min(rows[:2]) < 2048 or sum(rows) > 204800):
            raise ValueError('invalid KV wave partition')
        if not all(isinstance(h, str) for h in hosts):
            raise ValueError('expected IPv4 literals')
        ips = tuple(IPv4Address(h) for h in hosts)
        local = len(ips) == 3 and all(ip.is_loopback for ip in ips)
        shared = local and len(set(ips)) == 1
        if (len(ips) != 3 or (not shared and len(set(ips)) != 3)
                or not (local or all(any(ip in net for net in _PRIVATE) for ip in ips))):
            raise ValueError('expected explicit RFC1918 addresses or loopback test hosts')
        if not (type(port) is int and 1024 <= port <= 65535 - (7 if shared else 5)
                and math.isfinite(timeout) and timeout > 0):
            raise ValueError('invalid KV wave port or timeout')
        self._role, self._rows, self._timeout = role, tuple(rows), timeout
        i, head = 'ABC'.index(role), rank // 2
        leader = rank % 2 == 0
        self.sender = leader and i < 2
        self._next = 0
        self._incoming = None
        self._out = {}
        self._threads = []
        self._sockets = []
        self._failed = Event()
        self._closed = False
        deadline = monotonic() + timeout
        prefix = (b'WaveWire/1' + b''.join(ip.packed for ip in ips)
                  + struct.pack('!HIII', port, *rows) + session.encode('ascii'))

        def link(edge, fanout, server):
            # edge is the destination host index; each route identifies one head.
            src, dst = (_LOCAL, _LOCAL) if fanout else (hosts[edge - 1], hosts[edge])
            offset = 2 * edge if fanout else (6 if shared and edge == 2 else 0)
            route = prefix + bytes((edge, head, fanout))
            sock = _link(src, dst, port + offset + head, route, key, server, deadline)
            self._sockets.append(sock)
            return sock

        try:
            # Startup is a DAG: A -> B -> C, then the local followers.
            if i:
                self._incoming = link(i, not leader, True)
            if self.sender:
                self._out['lan'] = (link(i + 1, False, False), SimpleQueue())
            if i and leader:
                self._out['local'] = (link(i, True, False), SimpleQueue())
            for name, (sock, queue) in self._out.items():
                thread = Thread(target=self._send, args=(sock, queue),
                                name=f'wave-{role}{rank}-{name}')
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self._abort()
            raise

    def _interrupt(self):
        self._failed.set()
        # Wake a sibling blocked in queue.get as well as in SSL I/O.
        for _, queue in self._out.values():
            queue.put(None)
        for sock in self._sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _abort(self):
        self._interrupt()
        self._release()

    def _release(self):
        for thread in self._threads:
            thread.join()
        for sock in self._sockets:
            sock.close()
        self._out.clear()
        self._closed = True

    def _check(self):
        if self._failed.is_set():
            raise ConnectionError('KV wave transport failed; discard the run')

    def _send(self, sock, queue):
        try:
            while (item := queue.get()) is not None:
                if self._failed.is_set():
                    return
                layer, source, data = item
                deadline = monotonic() + self._timeout
                _write(sock, _FRAME.pack(layer, source.encode('ascii'), len(data)), deadline)
                _write(sock, data, deadline)
            if not self._failed.is_set():
                deadline = monotonic() + self._timeout
                _write(sock, b'END!', deadline)
                if _read(sock, 4, deadline) != b'ACK!':
                    raise ValueError('missing KV wave acknowledgement')
        except BaseException:
            self._interrupt()

    def exchange(self, layer: int, outgoing: memoryview | None, incoming: dict[str, memoryview]) -> None:
        if self._closed:
            self._check()
            raise RuntimeError('KV wave already closed')
        try:
            self._check()
            if type(layer) is not int or layer != self._next or not 0 <= layer < 52:
                raise ValueError('unexpected KV wave layer')
            full = layer % 4 == 3
            sources = {'A': set(), 'B': {'A'}, 'C': {'A', 'B'} if full else {'B'}}[self._role]
            if incoming.keys() != sources or self.sender != (outgoing is not None):
                raise ValueError('incorrect KV wave sources or sender')

            def size(source):
                return (self._rows['ABC'.index(source)] if full else 2048) * 512

            views = {s: _view(incoming[s], size(s), True) for s in sources}
            if self.sender:
                # In particular, start B -> C before waiting for A -> B.
                data = _view(outgoing, size(self._role), False)
                self._out['lan'][1].put((layer, self._role, data))
            deadline = monotonic() + self._timeout
            while views:
                header = _read(self._incoming, _FRAME.size, deadline)
                index, origin, length = _FRAME.unpack(header)
                source = origin.decode('ascii')
                if index != layer or source not in views or length != len(views[source]):
                    raise ValueError('invalid KV wave frame')
                data = views.pop(source)
                _read_into(self._incoming, data, deadline)
                if self.sender and full:  # B leader only; SWA never forwarded
                    self._out['lan'][1].put((layer, source, data))
                if 'local' in self._out:
                    self._out['local'][1].put((layer, source, data))
            self._check()
            self._next += 1
        except BaseException:
            self._abort()
            raise

    def close(self) -> None:
        """Drain all sends and verify the downstream ACK before acknowledging upstream."""
        if self._closed:
            self._check()
            return
        try:
            self._check()
            if self._next != 52:
                raise ValueError('incomplete KV wave layer sequence')
            deadline = monotonic() + self._timeout
            for _, queue in self._out.values():
                queue.put(None)
            for thread in self._threads:
                thread.join(_remaining(deadline))
                if thread.is_alive():
                    raise TimeoutError('KV wave drain timed out')
            self._check()
            if self._incoming is not None:
                if _read(self._incoming, 4, deadline) != b'END!':
                    raise ValueError('unexpected trailing KV wave frame')
                _write(self._incoming, b'ACK!', deadline)
        except BaseException:
            self._abort()
            raise
        self._release()
