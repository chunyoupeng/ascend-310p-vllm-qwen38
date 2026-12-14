"""Run next to vllm_router.py with python3 -m unittest test_vllm_router."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import vllm_router as router


class SharedPrefixTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = router.Backend("a", "http://a"), router.Backend("b", "http://b")
        state = patch.multiple(router, SHARED_PREFIX_MIN_BYTES=128, LONG_REQUEST_BYTES=128,
                               MAX_ACTIVE_PER_NODE=12, RR_COUNTER=0,
                               BACKENDS=[self.a, self.b], BACKEND_BY_NAME={"a": self.a, "b": self.b},
                               SESSION_STORE=router.SessionStore(), PREFIX_STORE=router.SessionStore())
        state.start()
        self.addCleanup(state.stop)

    def keys(self, user="A", headers=None, system="手册" * 64, **fields):
        data = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                **fields}
        return router.extract_routing_keys(headers or {}, json.dumps(data).encode())

    def test_distinct_sessions_share_only_the_prefix(self):
        session, prefix = self.keys()
        other, same = self.keys("B", {"x-session-id": "other"})
        self.assertNotEqual(session, other)
        self.assertIsNotNone(prefix)
        self.assertEqual(prefix, same)
        for scope in ({"model": "other"}, {"cache_salt": "tenant"}, {"tools": [{"name": "different"}]},
                      {"chat_template_kwargs": {"enable_thinking": True}}):
            self.assertNotEqual(prefix, self.keys(**scope)[1])

    def test_short_or_disabled_never_uses_user_text(self):
        self.assertIsNone(self.keys(user="a" * 2000, system="short")[1])
        self.assertIsNotNone(self.keys(system="", tools=[{"description": "a" * 200}])[1])
        router.SHARED_PREFIX_MIN_BYTES = 0
        self.assertIsNone(self.keys()[1])
        header, key = router.extract_routing_keys({"x-session-id": "xyz"}, b"not JSON")
        self.assertTrue(header.startswith("hdr:"))
        self.assertIsNone(key)

    def test_prefix_cannot_override_stickiness_load_bias_health_or_retry(self):
        router.PREFIX_STORE.put("p", "b")
        self.assertEqual(router.select_backend("new", set(), "p"), (self.b, "prefix"))
        router.SESSION_STORE.put("sticky", "a")
        self.assertEqual(router.select_backend("sticky", set(), "p"), (self.a, "hit"))
        self.b.active_requests = 1
        self.assertEqual(router.select_backend("busy", set(), "p")[0], self.a)
        self.b.active_requests = 0
        self.b.load_bias = 1
        self.assertEqual(router.select_backend("bias", set(), "p")[0], self.a)
        self.b.load_bias = 0
        self.assertEqual(router.select_backend("retry", {"b"}, "p")[0], self.a)
        self.b.healthy = False
        self.assertEqual(router.select_backend("new", set(), "p")[0], self.a)

    def test_long_request_avoids_new_sessions_but_keeps_stickiness(self):
        self.a.active_requests = self.a.active_long = 1
        self.b.active_requests = 5
        router.SESSION_STORE.put("session", "a")
        router.PREFIX_STORE.put("p", "a")
        self.assertEqual(router.select_backend("session", set(), "p")[0], self.a)
        self.assertEqual(router.select_backend("new", set(), "p")[0], self.b)
        self.assertEqual(router.select_backend(None, set())[0], self.b)
        self.assertEqual(router.select_backend("retry", {"b"})[0], self.a)
        self.a.active_long = 0
        self.assertEqual(router.select_backend("next", set())[0], self.a)

    def test_stream_affinity_before_client_disconnect(self):
        body = json.dumps({"messages": [{"role": "system", "content": "a" * 200},
                                        {"role": "user", "content": "hello"}]}).encode()
        _, prefix = router.extract_routing_keys({}, body)

        async def chunks():
            self.assertEqual(self.a.active_long, 1)
            yield b"data: [DONE]\n\n"

        client = MagicMock()
        upstream = SimpleNamespace(status=200, headers={}, reason="OK", content=SimpleNamespace(iter_any=chunks))
        client.request.return_value.__aenter__.return_value = upstream
        request = SimpleNamespace(read=AsyncMock(return_value=body), headers={}, method="POST", path="/v1/chat/completions",
                                  app={"client_session": client}, rel_url="/v1/chat/completions")
        for status in (503, 200):
            upstream.status = status
            response = AsyncMock()
            response.write_eof.side_effect = ConnectionResetError()
            with patch.object(router.web, "StreamResponse", return_value=response):
                asyncio.run(router.handle_proxy(request))
            self.assertEqual(router.PREFIX_STORE.get(prefix), "a" if status == 200 else None)
            self.assertEqual(self.a.active_requests, 0)
            self.assertEqual(self.a.active_long, 0)

    def test_no_prefix_uses_original_round_robin(self):
        self.assertEqual([router.select_backend(k, set())[0] for k in "1234"], [self.a, self.b] * 2)


if __name__ == "__main__":
    unittest.main()
