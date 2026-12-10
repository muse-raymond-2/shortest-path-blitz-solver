"""Shortest Path Blitz solver.

Reads one case from stdin:
    N M Q
    M lines: u v w   (directed edge u -> v with non-negative weight w)
    Q lines: s t     (query: shortest distance from s to t)

Writes one line per query: the exact minimum total weight, or -1 when
t is unreachable from s.

Algorithm: Dijkstra grouped by distinct source, each run stopping as
soon as every target of that source is settled. A stamp array avoids
clearing the distance array between runs, so a run only touches the
nodes it actually visits. Node labels are used directly as indices
into a size N+1 table, which works for both 0-based and 1-based input.
"""

import sys
import heapq  # binary heap: the workhorse of Dijkstra


def solve() -> None:
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    nums = iter(map(int, data))
    n = next(nums)
    m = next(nums)
    q = next(nums)

    adj = [[] for _ in range(n + 1)]
    for _ in range(m):
        u = next(nums)
        v = next(nums)
        w = next(nums)
        adj[u].append((v, w))

    # Group queries by source so each distinct source costs one Dijkstra.
    by_src = {}
    for i in range(q):
        s = next(nums)
        t = next(nums)
        lst = by_src.get(s)
        if lst is None:
            by_src[s] = [(t, i)]
        else:
            lst.append((t, i))

    ans = [-1] * q
    dist = [0] * (n + 1)
    seen = [0] * (n + 1)
    mark = 0
    heappush = heapq.heappush
    heappop = heapq.heappop

    for s, queries in by_src.items():
        # Distinct targets for this source; s == t answers itself.
        targets = {}
        for t, i in queries:
            if t == s:
                ans[i] = 0
            else:
                bucket = targets.get(t)
                if bucket is None:
                    targets[t] = [i]
                else:
                    bucket.append(i)
        remaining = len(targets)
        if remaining == 0 or not adj[s]:
            continue

        mark += 1
        seen[s] = mark
        dist[s] = 0
        heap = [(0, s)]
        tget = targets.get
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            bucket = tget(u)
            if bucket is not None:
                for i in bucket:
                    ans[i] = d
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != mark:
                    seen[v] = mark
                    dist[v] = nd
                    heappush(heap, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    heappush(heap, (nd, v))

    out = "\n".join(map(str, ans))
    if q:
        out += "\n"
    sys.stdout.write(out)


if __name__ == "__main__":
    solve()
