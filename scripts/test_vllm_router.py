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
                               SESSION_STORE=router.SessionStore(), PREFIX_STORE=router.PrefixStore())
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
            self.assertEqual(router.PREFIX_STORE.get(prefix), {"a"} if status == 200 else set())
            self.assertEqual(self.a.active_requests, 0)
            self.assertEqual(self.a.active_long, 0)

    def test_no_prefix_uses_original_round_robin(self):
        self.assertEqual([router.select_backend(k, set())[0] for k in "1234"], [self.a, self.b] * 2)

    def test_multi_backend_prefix_set_and_idle_expansion(self):
        c = router.Backend("c", "http://c")
        d = router.Backend("d", "http://d", load_bias=1, max_active=4, dynamic_bias=True)
        with patch.multiple(router, BACKENDS=[self.a, self.b, c, d],
                            BACKEND_BY_NAME={"a": self.a, "b": self.b, "c": c, "d": d},
                            RR_COUNTER=0):
            router.PREFIX_STORE.put("p", "a")
            router.PREFIX_STORE.put("p", "b")
            self.assertEqual(router.PREFIX_STORE.get("p"), {"a", "b"})
            # Both a and b are warmed and idle -> round-robin across warmed set only.
            picked = [router.select_backend(f"s{i}", set(), "p") for i in range(4)]
            self.assertEqual([b.name for b, _ in picked], ["a", "b", "a", "b"])
            self.assertTrue(all(aff == "prefix" for _, aff in picked))

            # Warmed node a becomes busy -> least-load picks warmed idle b.
            self.a.active_requests = 1
            self.assertEqual(router.select_backend("s_idle_warm", set(), "p"), (self.b, "prefix"))

            # Both warmed nodes busy (active_requests >= 1) while cold nodes c, d are idle -> expand!
            self.b.active_requests = 1
            exp1, aff1 = router.select_backend("s_exp1", set(), "p")
            self.assertIn(exp1.name, {"c", "d"})
            self.assertEqual(aff1, "new")
            exp1.active_requests = 1
            router.PREFIX_STORE.put("p", exp1.name)
            exp2, aff2 = router.select_backend("s_exp2", set(), "p")
            self.assertEqual({exp1.name, exp2.name}, {"c", "d"})
            self.assertEqual(aff2, "new")
            router.PREFIX_STORE.put("p", exp2.name)
            self.assertEqual(router.PREFIX_STORE.get("p"), {"a", "b", "c", "d"})

    def test_sticky_overflow_escape_to_idle_node(self):
        c = router.Backend("c", "http://c")
        with patch.multiple(router, BACKENDS=[self.a, self.b, c],
                            BACKEND_BY_NAME={"a": self.a, "b": self.b, "c": c},
                            RR_COUNTER=0):
            router.SESSION_STORE.put("s_long", "a")
            router.PREFIX_STORE.put("p", "b")
            # Short unqueued decode on a keeps stickiness even when idle peers exist.
            self.a.active_requests = 1
            self.a.active_long = 0
            self.assertEqual(router.select_backend("s_long", set(), "p"), (self.a, "hit"))

            # active_long > 0 with idle healthy peer -> overflow escape (prefers warmed idle peer b)!
            self.a.active_long = 1
            chosen, aff = router.select_backend("s_long", set(), "p")
            self.assertEqual((chosen, aff), (self.b, "overflow"))
            self.assertEqual(router.SESSION_STORE.get("s_long"), "b")

            # Queued (waiting_requests > 0) with idle healthy peer c -> overflow escape to c!
            self.b.active_requests = 1
            self.b.waiting_requests = 1
            chosen2, aff2 = router.select_backend("s_long", set(), "p")
            self.assertEqual((chosen2, aff2), (c, "overflow"))
            self.assertEqual(router.SESSION_STORE.get("s_long"), "c")

    def test_ljsan1_dynamic_bias_max_concurrency_4_and_ljsan2_8004(self):
        by_name = {b.name: b for b in router.ALL_BACKENDS}
        self.assertEqual(by_name["ljsan2"].url, "http://192.168.1.14:8004")
        l1 = router.Backend("ljsan1", "http://192.168.1.13:8000", load_bias=1, max_active=4, dynamic_bias=True)
        l2 = router.Backend("ljsan2", "http://192.168.1.14:8004", load_bias=0)
        # Idle ljsan1 has effective_load_bias == 0 and load == 0.
        self.assertEqual(l1.effective_load_bias, 0)
        self.assertEqual(l1.load, 0)
        self.assertEqual(l1.effective_max_active, 4)
        # When active_requests >= 1, bias activates.
        l1.active_requests = 1
        self.assertEqual(l1.effective_load_bias, 1)
        self.assertEqual(l1.load, 2)

        with patch.multiple(router, BACKENDS=[l2, l1], BACKEND_BY_NAME={"ljsan2": l2, "ljsan1": l1}, RR_COUNTER=0):
            # At concurrency 4, ljsan1 is full and overflows even sticky sessions to ljsan2 (at 6 < 12).
            l1.active_requests = 4
            l2.active_requests = 6
            router.SESSION_STORE.put("s_l1", "ljsan1")
            self.assertTrue(l1.is_full)
            self.assertFalse(l2.is_full)
            self.assertEqual(router.select_backend("s_l1", set()), (l2, "overflow"))
            self.assertEqual(router.select_backend("s_new", set())[0], l2)

        parsed = router.build_backends(
            "ljsan2=http://192.168.1.14:8004/,ljsan3",
            catalog=[router.Backend("ljsan2", "http://old"), router.Backend("ljsan3", "http://3:8000")],
        )
        self.assertEqual([(b.name, b.url) for b in parsed],
                         [("ljsan2", "http://192.168.1.14:8004"), ("ljsan3", "http://3:8000")])

    def test_header_key_hit_short_circuits_json_loads(self):
        hdrs = {"x-session-id": "fast-agent-session"}
        hkey, _ = router.extract_routing_keys(hdrs, b"")
        self.assertIsNotNone(hkey)
        router.SESSION_STORE.put(hkey, "a")
        big_body = b'{"messages":[{"role":"system","content":"' + (b"x" * 200000) + b'"}]}'
        with patch.object(router.json, "loads", side_effect=AssertionError("json.loads must not run")):
            got_session, got_prefix = router.extract_routing_keys(hdrs, big_body)
        self.assertEqual((got_session, got_prefix), (hkey, None))

    def test_local_probes_and_invalid_path_404(self):
        client = MagicMock()

        def make_req(method, path):
            return SimpleNamespace(
                read=AsyncMock(side_effect=AssertionError("body must not be read for local/404 paths")),
                headers={},
                method=method,
                path=path,
                rel_url=path,
                app={"client_session": client},
            )

        resp_h = asyncio.run(router.handle_proxy(make_req("GET", "/v1/health")))
        self.assertEqual(resp_h.status, 200)
        self.assertEqual(json.loads(resp_h.text)["status"], "ok")

        resp_m = asyncio.run(router.handle_proxy(make_req("HEAD", "/v1/models")))
        self.assertEqual(resp_m.status, 200)

        self.a.healthy = self.b.healthy = False
        self.assertEqual(asyncio.run(router.handle_proxy(make_req("GET", "/v1/health"))).status, 503)
        self.assertEqual(asyncio.run(router.handle_proxy(make_req("HEAD", "/v1/models"))).status, 503)
        self.a.healthy = self.b.healthy = True

        for bad_path in ("/v1/.env", "/.env", "/v1/models/.git", "/v1/..", "/favicon.ico", "/v1/unknown_probe"):
            resp_bad = asyncio.run(router.handle_proxy(make_req("GET", bad_path)))
            self.assertEqual(resp_bad.status, 404, bad_path)

        client.request.assert_not_called()
        self.assertEqual(self.a.total_requests + self.b.total_requests, 0)

    def test_heterogeneous_model_routing_and_models_aggregation(self):
        q1 = router.Backend("ljsan1", "http://q1", models={"Qwen/Qwen3.8-27B", "Qwen3.8-27B"},
                            model_entries=[{"id": "Qwen/Qwen3.8-27B", "object": "model"}, {"id": "Qwen3.8-27B", "object": "model"}])
        q3 = router.Backend("ljsan3", "http://q3", models={"Qwen/Qwen3.8-27B", "Qwen3.8-27B"},
                            model_entries=[{"id": "Qwen/Qwen3.8-27B", "object": "model"}, {"id": "Qwen3.8-27B", "object": "model"}])
        m2 = router.Backend("ljsan2", "http://m2", models={"Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-1.5-30B"},
                            model_entries=[{"id": "Muse-Glimmer-1.5-30B", "object": "model"}])
        m4 = router.Backend("ljsan4", "http://m4", models={"Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-1.5-30B"},
                            model_entries=[{"id": "Muse-Glimmer-1.5-30B", "object": "model"}])
        with patch.multiple(router, BACKENDS=[q1, q3, m2, m4],
                            BACKEND_BY_NAME={"ljsan1": q1, "ljsan3": q3, "ljsan2": m2, "ljsan4": m4},
                            RR_COUNTER=0, SESSION_STORE=router.SessionStore(), PREFIX_STORE=router.PrefixStore()):
            # Same session switching models must never stick to wrong model backend
            b_q, _ = router.select_backend("hdr:same", set(), None, req_model="Qwen3.8-27B")
            self.assertIn(b_q.name, {"ljsan1", "ljsan3"})
            b_m, _ = router.select_backend("hdr:same", set(), None, req_model="Muse-Glimmer-1.5-30B")
            self.assertIn(b_m.name, {"ljsan2", "ljsan4"})
            # Sticky hit stays on same backend for same model
            b_m2, aff_m2 = router.select_backend("hdr:same", set(), None, req_model="Muse-Glimmer-1.5-30B")
            self.assertEqual((b_m2.name, aff_m2), (b_m.name, "hit"))
            # Basename matching works (meta-models/Muse-Glimmer-1.5-30B -> Muse pool)
            b_alias, _ = router.select_backend("hdr:new", set(), None, req_model="meta-models/Muse-Glimmer-1.5-30B")
            self.assertIn(b_alias.name, {"ljsan2", "ljsan4"})
            # Aggregated /v1/models lists both Qwen and Muse deduplicated
            req = SimpleNamespace(read=AsyncMock(), headers={}, method="GET", path="/v1/models",
                                  rel_url="/v1/models", app={"client_session": MagicMock()})
            resp = asyncio.run(router.handle_proxy(req))
            self.assertEqual(resp.status, 200)
            ids = [x["id"] for x in json.loads(resp.text)["data"]]
            self.assertEqual(ids, ["Qwen/Qwen3.8-27B", "Qwen3.8-27B", "Muse-Glimmer-1.5-30B"])


if __name__ == "__main__":
    unittest.main()
