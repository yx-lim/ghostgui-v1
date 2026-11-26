"""Synchronous single-client attachment, usable without Qt or the MCP SDK."""
import socket
from threading import RLock

from .protocol import VERSION, MAX_RESPONSE, BridgeError, find_discovery, read_discovery, read_message, write_message


class BridgeClient:
    def __init__(self, discovery_file=None, *, timeout=125):
        identity = read_discovery(find_discovery(discovery_file))
        self.socket = socket.create_connection((identity['host'], identity['port']), timeout=timeout)
        self.stream = self.socket.makefile('rwb')
        self._lock = RLock()
        try:
            write_message(self.stream, {key: identity[key] for key in ('version', 'session_id', 'token')})
            self.info = read_message(self.stream, 4096)
            if not self.info.get('ok'):
                raise BridgeError(self.info.get('message', 'bridge connection refused'))
            if self.info.get('version') != VERSION or self.info.get('session_id') != identity['session_id']:
                raise BridgeError('GUI bridge identity changed')
        except Exception:
            self.close()
            raise

    def call(self, name, arguments):
        with self._lock:
            try:
                write_message(self.stream, {'name': name, 'arguments': arguments}, limit=262144)
                return read_message(self.stream, MAX_RESPONSE)
            except (OSError, EOFError, ValueError) as error:
                self.close()
                raise BridgeError('GUI bridge disconnected; no headless fallback during an attached session. '
                                  'The next call reconnects once the GUI allows external agent control again') from error

    def close(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.stream.close()
        self.socket.close()


class ReconnectingBridgeClient:
    """Bridge client that reattaches after the GUI restarts its bridge.

    Toggling "Allow external agent control" (or restarting the GUI) creates a
    new token, port and discovery file, which used to leave an attached MCP
    server returning ``bridge_disconnected`` until it was restarted. When the
    connection is gone, the next call rediscovers and reconnects *before*
    sending. A call that fails after it was sent is never retried, because the
    GUI may already have executed it. The first result after a reconnect
    carries ``bridge_reconnected`` with the new session identity, because the
    GUI's candidate and project may differ from the previous session.
    """

    def __init__(self, discovery_file=None, *, connect=BridgeClient):
        self.discovery_file = discovery_file
        self._connect = connect
        self._lock = RLock()
        self._client = connect(discovery_file)
        self.info = self._client.info

    def _ensure_connected(self):
        if self._client is not None:
            return False
        try:
            self._client = self._connect(self.discovery_file)
        except Exception as error:
            raise BridgeError(
                'GUI bridge is not available; enable "Allow external agent control" '
                f'in GhostGUI, then retry ({error})'
            ) from error
        self.info = self._client.info
        return True

    def call(self, name, arguments):
        with self._lock:
            reconnected = self._ensure_connected()
            try:
                wire = self._client.call(name, arguments)
            except Exception:
                self._client = None
                raise
            if reconnected and isinstance(wire.get('payload'), dict):
                wire = {**wire, 'payload': {
                    **wire['payload'],
                    'bridge_reconnected': {'session_id': self.info.get('session_id')},
                }}
            return wire

    def close(self):
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
