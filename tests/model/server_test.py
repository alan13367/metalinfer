#!/usr/bin/env python3
"""End-to-end checks against a running server:  server_test.py [port]"""
import http.client, json, sys, threading, time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"\n     {detail}"), flush=True)


def post(body, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", path, body if isinstance(body, str) else json.dumps(body))
    r = c.getresponse()
    return r.status, json.loads(r.read())


def stream(body, stop_when=None):
    """Collects a streamed reply; stop_when(reply) hangs up."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body))
    r = c.getresponse()
    out = dict(content="", reasoning="", calls=[], finish=None, usage=None, done=False)
    for line in r:
        line = line.decode().strip()
        if stop_when and line and stop_when(out):
            r.close(); c.close()
            break
        if line == "data: [DONE]":
            out["done"] = True
        elif line.startswith("data: "):
            j = json.loads(line[6:])
            out["usage"] = j.get("usage") or out["usage"]
            for choice in j["choices"]:
                d = choice["delta"]
                out["content"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or ""
                for t in d.get("tool_calls", []):
                    if t["index"] == len(out["calls"]):
                        out["calls"].append({"id": t["id"], "type": "function", "function": {"name": t["function"]["name"], "arguments": ""}})
                    out["calls"][t["index"]]["function"]["arguments"] += t["function"]["arguments"]
                out["finish"] = choice["finish_reason"] or out["finish"]
    return out


def user(text, **more):
    return dict({"messages": [{"role": "user", "content": text}], "temperature": 0}, **more)


def tool(name, **params):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in params.items()}, "required": list(params)}}}


quiet = {"reasoning_effort": "off"}
salt = f"(request {time.time()}) "   # keeps earlier runs out of the cache

weather = tool("get_weather", city="string", days="integer")
q = user("What is the weather in Lima and in Oslo for the next 3 days? Call the tool for both at once.", tools=[weather])
a = stream(q)
args = [json.loads(c["function"]["arguments"]) for c in a["calls"]]
check("two tool calls, streamed", a["finish"] == "tool_calls" and sorted(x["city"] for x in args) == ["Lima", "Oslo"] and all(x["days"] == 3 for x in args), a)
q["messages"] += [{"role": "assistant", "content": a["content"], "reasoning_content": a["reasoning"], "tool_calls": a["calls"]}]
q["messages"] += [{"role": "tool", "tool_call_id": c["id"], "content": x["city"] + ": 17C"} for c, x in zip(a["calls"], args)]
b = stream(q)
check("answer uses the results", b["finish"] == "stop" and "17" in b["content"] and b["done"], b)
check("second turn comes from the cache", b["usage"]["prompt_tokens_details"]["cached_tokens"] >= a["usage"]["prompt_tokens"] - 1, b["usage"])

s, r = post(user("Say OK.", **quiet))
check("plain reply without reasoning", s == 200 and "OK" in r["choices"][0]["message"]["content"] and "reasoning_content" not in r["choices"][0]["message"], r)
s, r = post(user("Count from 1 to 20, separated by spaces.", stop=["7 8"], **quiet))
check("stop string", r["choices"][0]["message"]["content"].strip() == "1 2 3 4 5 6" and r["choices"][0]["finish_reason"] == "stop", r)
s, r = post(user("Count from 1 to 20, separated by spaces.", max_tokens=9, **quiet))
check("max_tokens", r["usage"]["completion_tokens"] == 9 and r["choices"][0]["finish_reason"] == "length", r)

# After a few equal turns the end of the reply is drafted as well; it still has to end there.
pongs = [m for i in range(4) for m in ({"role": "user", "content": f"Ping {i}. Answer with the word pong only."}, {"role": "assistant", "content": "pong"})]
texts = [post({"messages": pongs[:-1], "seed": i, "max_tokens": 50, **quiet})[1]["choices"][0]["message"]["content"] for i in range(5)]
check("a drafted end token ends the reply", all(t.strip(" .!").lower() == "pong" for t in texts), texts)

for name, body in (("broken JSON", "{bad"), ("no messages", {"messages": []}), ("unknown role", {"messages": [{"role": "wizard", "content": "x"}]})):
    s, r = post(body)
    check(f"400 for {name}", s == 400 and r["error"]["message"], r)
s, r = post(user("word " * 1_100_000))
check("400 when the prompt is too long", s == 400 and r["error"]["code"] == "context_length_exceeded", r)
check("404 for other paths", post({}, "/v1/nope")[0] == 404)

long = user(salt + " ".join(f"Line {i} says {i * 7919 % 1000}." for i in range(2500)) + " What does line 1200 say? Only the number.", max_tokens=20, **quiet)
start = time.time()
stream(long, stop_when=lambda _: time.time() - start > 5)
a = stream(long)
check("cancelled prefill is resumed", a["usage"]["prompt_tokens_details"]["cached_tokens"] >= 2048, a["usage"])
check("finds a line in a long prompt", str(1200 * 7919 % 1000) in a["content"], a["content"])

replies = {}
threads = [threading.Thread(target=lambda i=i: replies.update({i: stream(user(f"Repeat exactly: token-{i}", **quiet))})) for i in range(4)]
for t in threads: t.start()
for t in threads: t.join()
check("parallel requests keep apart", all(f"token-{i}" in replies[i]["content"] for i in range(4)), replies)

print("all passed" if not failed else f"{failed} failed")
sys.exit(failed > 0)
