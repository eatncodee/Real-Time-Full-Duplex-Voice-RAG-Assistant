import socket

import pytest

import app.main
import app.services.streaming as streaming

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "testserver", "test"}


@pytest.fixture(autouse=True)
def no_external_network():
    """Tests never reach a real service: they would spend credit, depend on the network, and hang on a slow DNS.

    Found in Phase 8: the head-start search made every Brain test send a real Gemini embedding request.
    Any lookup of a non-local host is refused, and fails the test at teardown even when the code under test
    swallowed the error (the head-start search does, by design).
    """
    real_getaddrinfo = socket.getaddrinfo
    attempts: list[str] = []

    def local_only(host, *args, **kwargs):
        if host not in LOCAL_HOSTS:
            attempts.append(host)
            raise OSError(f"test tried to reach {host!r}; use a fake")
        return real_getaddrinfo(host, *args, **kwargs)

    # Its own patch context, not the shared `monkeypatch`: that one must be undone before the app's shutdown in
    # the client fixture (tests/voice/test_livekit_session.py), and a fixture set up first is torn down last.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", local_only)
        # Searches embed the query with Gemini: answer with no documents unless a test supplies its own.
        patch.setattr(streaming, "search_documents", lambda query: "No relevant docs found")
        patch.setattr(app.main, "search_documents", lambda query: "No relevant docs found")
        yield
    assert not attempts, f"test tried to reach {sorted(set(attempts))}; use a fake"
