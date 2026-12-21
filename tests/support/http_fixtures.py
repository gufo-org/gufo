"""Loopback HTTP, HTTPS, HTTP proxy and SOCKS5 proxy fixtures that record
every request head, for tests/tooling/eval/http_client_parity.py and tests/ext/extension_manager/http_client_golden.py."""

import errno
import socket
import ssl
import struct
import sys
import threading


def read_head(conn):
    """((request line, [(name, value)]), bytes after the head), or None."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return None, b""
        data += chunk
    head, rest = data.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    headers = [tuple(part.strip() for part in line.split(":", 1)) for line in lines[1:]]
    return (lines[0], headers), rest


def header(head, name):
    return next((v for k, v in head[1] if k.lower() == name), None)


def close_hard(conn):
    linger = struct.pack("HH" if sys.platform == "win32" else "ii", 1, 0)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
    conn.close()


def tls(fixtures, cert):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(f"{fixtures}/{cert}", f"{fixtures}/server.key")
    return context


def listen():
    """Listeners on 127.0.0.1 and, where the host has it, [::1], on one port.
    `localhost` resolves to both and clients try [::1] first, so a port held
    on 127.0.0.1 alone lets them reach whatever else holds it on [::1]."""
    for _ in range(100):
        v4 = socket.create_server(("127.0.0.1", 0))
        port = v4.getsockname()[1]
        try:
            return port, [v4, socket.create_server(("::1", port), family=socket.AF_INET6)]
        except OSError as error:
            # Windows reports WSAEADDRINUSE.
            if error.errno not in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", None)):
                return port, [v4]  # No IPv6 loopback.
            v4.close()
    raise OSError(errno.EADDRINUSE, "no port free on both 127.0.0.1 and [::1]")


class Server:
    """A loopback listener; each connection runs `handle(server, conn)` on its
    own thread. `records` collects request heads, `mode` steers handlers."""

    def __init__(self, handle, context=None):
        self.handle, self.context, self.records, self.mode = handle, context, [], "ok"
        self.port, socks = listen()
        for sock in socks:
            threading.Thread(target=self.serve, args=(sock,), daemon=True).start()

    def serve(self, sock):
        while True:
            conn, _ = sock.accept()
            threading.Thread(target=self.run, args=(conn,), daemon=True).start()

    def run(self, conn):
        try:
            if self.context:
                conn = self.context.wrap_socket(conn, server_side=True)
            self.handle(self, conn)
        except (OSError, ssl.SSLError):
            pass
        finally:
            conn.close()


def pipe(source, target):
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    for sock in (source, target):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def splice(conn, port, rest=b""):
    """Forwards `conn` to 127.0.0.1:`port` both ways until either closes."""
    upstream = socket.create_connection(("127.0.0.1", port))
    upstream.sendall(rest)
    back = threading.Thread(target=pipe, args=(upstream, conn))
    back.start()
    pipe(conn, upstream)
    back.join()
    upstream.close()


def proxy(server, conn):
    """CONNECT or absolute-form forwarding to the fixture origins; any target
    host goes to 127.0.0.1. `server.mode` refuses or stalls CONNECT."""
    head, rest = read_head(conn)
    if head is None:
        return None
    server.records.append(head)
    method, target, version = head[0].split(" ")
    if method == "CONNECT":
        if server.mode == "stall":
            return threading.Event().wait(2)
        if server.mode in ("403", "407"):
            return conn.sendall(b"HTTP/1.1 %s No\r\nContent-Length: 0\r\n\r\n" % server.mode.encode())
        port = int(target.rsplit(":", 1)[1])
        conn.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
    else:
        authority, _, path = target.split("://", 1)[1].partition("/")
        port = int(authority.rsplit(":", 1)[1]) if ":" in authority else 80
        lines = [f"{method} /{path} {version}"] + [f"{k}: {v}" for k, v in head[1]]
        rest = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + rest
    return splice(conn, port, rest)


def socks5(server, conn):
    """SOCKS5 without authentication or with any user and password; records
    ("SOCKS5", [("target", host:port)]) and forwards to 127.0.0.1."""
    def read(n):
        data = b""
        while len(data) < n:
            chunk = conn.recv(n - len(data))
            if not chunk:
                raise OSError("closed")
            data += chunk
        return data
    methods = read(read(2)[1])
    if 2 in methods:
        conn.sendall(b"\x05\x02")
        read(read(2)[1])
        read(read(1)[0])
        conn.sendall(b"\x01\x00")
    else:
        conn.sendall(b"\x05\x00")
    kind = read(4)[3]
    if kind == 3:
        host = read(read(1)[0]).decode()
    else:
        host = socket.inet_ntop(socket.AF_INET if kind == 1 else socket.AF_INET6, read(4 if kind == 1 else 16))
    port = struct.unpack(">H", read(2))[0]
    server.records.append(("SOCKS5", [("target", f"{host}:{port}")]))
    conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00")
    splice(conn, port)
