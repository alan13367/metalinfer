#!/usr/bin/env python3
"""End-to-end checks against a running server:  server_test.py [port]"""
import base64, http.client, json, struct, sys, threading, time, zlib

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


def picture(width, height, color):
    """A PNG as a data: URL; color(x, y) gives (red, green, blue)."""
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + bytes(v for x in range(width) for v in color(x, y)) for y in range(height))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def show(url, **more):
    return {"type": "image_url", "image_url": {"url": url, **more}}


def words(text):
    return {"type": "text", "text": text}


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
check("cancelled prefill is resumed", a["usage"]["prompt_tokens_details"]["cached_tokens"] >= 1024, a["usage"])
check("finds a line in a long prompt", str(1200 * 7919 % 1000) in a["content"], a["content"])

red, blue, green = (255, 0, 0), (0, 0, 255), (0, 160, 0)
halves = lambda left, right: picture(640, 384, lambda x, y: left if x < 320 else right)
ask = "Which colour is the left half, and which the right? Answer in the form: left, right"
both = [post(user([show(halves(*c)), words(salt + ask)], **quiet))[1] for c in ((red, blue), (green, red), (red, blue))]
texts = [r["choices"][0]["message"]["content"].lower() for r in both]
check("sees a picture", "red" in texts[0] and "blue" in texts[0] and texts[0].index("red") < texts[0].index("blue"), texts)
check("pictures of one size are told apart", "green" in texts[1] and "red" in texts[1] and "blue" not in texts[1], texts)
check("the first one again", texts[2] == texts[0], texts)
glimmer = "glimmer" in both[0]["model"].lower()   # a token of it covers 28x28 pixels instead of 32x32
check("a picture takes the tokens it should", both[0]["usage"]["prompt_tokens"] - post(user(salt + ask, **quiet))[1]["usage"]["prompt_tokens"] == (23 * 14 if glimmer else 20 * 12) + 2, both[0]["usage"])
talk = user([show(halves(blue, green)), words(salt + ask)], **quiet)
a = stream(talk)
talk["messages"] += [{"role": "assistant", "content": a["content"]}, {"role": "user", "content": "And which of the two is on the right? One word."}]
b = stream(talk)
check("a question about an earlier picture", "green" in b["content"].lower(), b)
check("which comes from the cache", b["usage"]["prompt_tokens_details"]["cached_tokens"] >= a["usage"]["prompt_tokens"] - 1, b["usage"])
shot = tool("screenshot")
talk = user("Take a screenshot and tell me its two colours.", tools=[shot], **quiet)
talk["messages"] += [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": "c1", "content": [words("Done:"), show(halves(green, blue))]}]
a = stream(talk)
check("a picture from a tool", "green" in a["content"].lower() and "blue" in a["content"].lower(), a)
large = picture(1600, 1200, lambda x, y: (x * 7 & 255, y * 5 & 255, x * y >> 8 & 255))
length = lambda content: post(user(content, max_tokens=1, **quiet))[1]["usage"]["prompt_tokens"]
sizes = [length([show(large, detail=d), words("Hi")]) - length("Hi") for d in ("low", "auto", "high")]
check("detail sets the size", sizes[0] < 340 < 1300 < sizes[1] < 2010 < sizes[2] if glimmer else sizes[0] < 260 < 1300 < sizes[1] < 1540 < sizes[2], sizes)
for name, url in (("a damaged picture", halves(red, blue)[:-400]), ("no picture", "data:image/png;base64,SGVsbG8="), ("a data: URL without base64", "data:image/png,abc")):
    s, r = post(user([show(url), words("Hi")], **quiet))
    check(f"400 for {name}", s == 400 and "image" in r["error"]["message"], r)
s, r = post(user([show("https://example.com/cat.png"), words("What did I attach? If you cannot see it, say CANNOT.")], **quiet))
check("a picture elsewhere is not fetched", s == 200 and "cannot" in r["choices"][0]["message"]["content"].lower(), r)
views = [show(picture(1500, 1000, lambda x, y: (x + i * 40 & 255, y & 255, i * 30))) for i in range(6)]
start = time.time()
stream(user(views + [words(salt)], **quiet), stop_when=lambda _: time.time() - start > 1)
s, r = post(user("Say OK.", **quiet))
took = time.time() - start
check("hanging up ends the work on pictures", s == 200 and took < (10 if glimmer else 6), f"{took:.1f}s")   # one of them takes 4 s or 1.3 s

replies = {}
threads = [threading.Thread(target=lambda i=i: replies.update({i: stream(user(f"Repeat exactly: token-{i}", **quiet))})) for i in range(4)]
for t in threads: t.start()
for t in threads: t.join()
check("parallel requests keep apart", all(f"token-{i}" in replies[i]["content"] for i in range(4)), replies)

print("all passed" if not failed else f"{failed} failed")
sys.exit(failed > 0)
