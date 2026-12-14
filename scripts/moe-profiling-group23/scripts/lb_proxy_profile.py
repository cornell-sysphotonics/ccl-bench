"""Least-outstanding-requests HTTP proxy for C5 (two independent vLLM replicas behind one port).

`vllm bench serve` talks to one endpoint; this forwards each request to the replica with the
fewest requests in flight and streams the response back unchanged. Started by
scripts/run_workload.py for C5; runs in the GPU env (aiohttp ships with vLLM).

    python scripts/lb_proxy.py --port 8000 --upstream http://localhost:8100 http://nid001235:8100

GET /health answers for the proxy itself; run_workload.py checks each replica's /health directly.
GET /stats returns per-upstream request counts, to confirm the load was split.
"""
import argparse
import asyncio
import json

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


def make_app(upstreams):
    inflight = {u: 0 for u in upstreams}
    served = {u: 0 for u in upstreams}
    turn = [0]  # alternates between replicas when they're equally loaded

    async def startup(app):
        # No total timeout: long decode requests at low concurrency can run for minutes.
        app["session"] = ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=None))

    async def cleanup(app):
        await app["session"].close()

    def pick():
        low = min(inflight.values())
        tied = [u for u in upstreams if inflight[u] == low]
        turn[0] += 1
        return tied[turn[0] % len(tied)] if len(tied) > 1 else tied[0]

    async def health(_):
        return web.Response(text="ok")

    async def stats(_):
        return web.json_response({"inflight": inflight, "served": served})

    async def profile_all(request):
        body = await request.read()

        async def call(upstream):
            try:
                async with request.app["session"].post(
                    upstream + request.path,
                    data=body,
                    timeout=ClientTimeout(total=300),
                ) as resp:
                    return {
                        "upstream": upstream,
                        "status": resp.status,
                        "body": await resp.text(),
                    }
            except Exception as exc:
                return {
                    "upstream": upstream,
                    "status": 502,
                    "error": repr(exc),
                }

        results = await asyncio.gather(
            *(call(u) for u in upstreams)
        )

        print(request.path, results, flush=True)
        ok = all(200 <= r["status"] < 300 for r in results)

        return web.json_response(
            {"replicas": results},
            status=200 if ok else 502,
        )

    async def forward(request):
        upstream = pick()
        inflight[upstream] += 1
        try:
            body = await request.read()
            headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
            async with request.app["session"].request(request.method, upstream + request.rel_url.path_qs,
                                                      data=body, headers=headers) as up:
                resp = web.StreamResponse(status=up.status, headers={
                    k: v for k, v in up.headers.items() if k.lower() not in HOP_BY_HOP})
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                served[upstream] += 1
                return resp
        except ClientError as e:  # replica down or connection dropped before a response started
            print(f"upstream {upstream} failed: {e!r}", flush=True)
            return web.json_response({"error": f"upstream {upstream} failed: {e}"}, status=502)
        finally:
            inflight[upstream] -= 1

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/health", health)
    app.router.add_get("/stats", stats)
    app.router.add_post("/start_profile", profile_all)
    app.router.add_post("/stop_profile", profile_all)
    app.router.add_route("*", "/{tail:.*}", forward)
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--upstream", nargs="+", required=True, help="replica base URLs, e.g. http://localhost:8100")
    args = p.parse_args()
    upstreams = [u.rstrip("/") for u in args.upstream]
    print(json.dumps({"port": args.port, "upstreams": upstreams}), flush=True)
    web.run_app(make_app(upstreams), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
