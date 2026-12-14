#!/usr/bin/env python3
"""Replay synthetic, isolated Agent/tool and support sessions on a router or backend."""
import argparse
import json
import secrets
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


LOOKUP = {"type": "function", "function": {
    "name": "lookup_order", "description": "查询订单当前物流状态和取件码",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]},
}}


def chat(base: str, session: str, messages: list[dict], agent: bool) -> dict:
    body = {"model": "Qwen3.8-27B", "temperature": 0, "max_tokens": 160,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": messages,
            "stream": True, "stream_options": {"include_usage": True}}
    if agent:
        body["tools"] = [LOOKUP]
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Session-Id": session})
    start = time.perf_counter()
    first = None
    content = ""
    call_id = name = arguments = ""
    finish = None
    usage = {}
    with urllib.request.urlopen(request, timeout=240) as response:
        backend = response.headers.get("X-Routed-Backend", base)
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice["delta"]
                finish = choice.get("finish_reason") or finish
                if first is None and (delta.get("content") or delta.get("tool_calls")):
                    first = time.perf_counter()
                content += delta.get("content") or ""
                for call in delta.get("tool_calls") or []:
                    if call["index"] != 0:
                        raise ValueError("unexpected second tool call")
                    call_id += call.get("id") or ""
                    fn = call.get("function") or {}
                    name += fn.get("name") or ""
                    arguments += fn.get("arguments") or ""
    end = time.perf_counter()
    if first is None or finish not in ("stop", "tool_calls") or "\ufffd" in content + arguments:
        raise ValueError(f"invalid output: {finish=} {content=} {arguments=}")
    result = {"backend": backend, "prompt": usage["prompt_tokens"],
              "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
              "output": usage["completion_tokens"], "ttft_ms": round((first - start) * 1000),
              "e2e_ms": round((end - start) * 1000)}
    if name:
        result["call"] = {"id": call_id, "type": "function",
                          "function": {"name": name, "arguments": arguments}}
    else:
        result["answer"] = content
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--case", choices=("agent", "support"), required=True)
    parser.add_argument("--lines", type=int, default=256)
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    agent = args.case == "agent"
    # Unique early marker separates cold starts without flushing the server KV cache.
    run = f"{secrets.randbelow(10**12):012d}"
    handbook = f"手册版本 {run}。" + "".join(
        f"网点{i:04d}：包裹签收异常时核对订单信息，记录处理进度，不得直接承诺退款。\n"
        for i in range(args.lines))
    instruction = ("查询订单必须先调用 lookup_order 一次，再根据返回结果告知取件码。" if agent else
                   "只根据用户提供的物流记录，回复取件网点、取件码和取件注意事项，不能编造信息。")

    def session(i: int) -> None:
        sid, order, code = f"{run}-{i}", f"AB{81321+i}", str(630041 + i)
        question = (f"请查订单 {order} 的取件码。" if agent else
                    f"我的订单{order}已到网点{i:04d}，短信写着取件码{code}，我该怎么取？请复述取件码。")
        messages = [{"role": "system", "content": handbook + instruction},
                    {"role": "user", "content": question}]
        if agent:
            tool = chat(args.base, sid, messages, True)
            call = tool.pop("call")
            fn = call["function"]
            if not call["id"] or fn["name"] != "lookup_order" or json.loads(fn["arguments"]) != {"order_id": order}:
                raise ValueError(f"incorrect tool call: {call}")
            print(json.dumps(dict(tool, session=i, turn="lookup")), flush=True)
            messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": call["id"], "content": f"已到站，取件码{code}"}])
        reply = chat(args.base, sid, messages, agent)
        answer = reply.pop("answer")
        if code not in answer or any(str(630041 + j) in answer for j in range(args.sessions) if j != i):
            raise ValueError(f"wrong pickup code for session {i}: {answer}")
        if agent and tool["backend"] != reply["backend"]:
            raise ValueError("session moved between tool call and response")
        print(json.dumps(dict(reply, session=i, turn="answer")), flush=True)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(session, range(args.sessions)))
    print(json.dumps({"case": args.case, "concurrency": args.concurrency, "sessions": args.sessions,
                      "elapsed_s": round(time.perf_counter() - start, 3)}))


if __name__ == "__main__":
    main()
