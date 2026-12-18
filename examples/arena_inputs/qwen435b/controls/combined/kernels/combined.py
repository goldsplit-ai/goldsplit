"""Exercise the decoder, output projection, prefix cache and scheduler in one engine."""


def forward(module, *args, **kwargs):
    return module.forward(*args, **kwargs)


def cache(manager):
    return type(manager)


def order(view):
    return sorted(range(len(view)), key=lambda i: view[i][0] - view[i][2])


def plan(view):
    # Visit decode requests first and leave unfinished prefills near the eviction end.
    rows = view["running"]
    if not view["waiting"] and all(done >= prompt for prompt, done in rows):
        return {}
    return {
        "order": sorted(range(len(rows)), key=lambda i: rows[i][1] < rows[i][0]),
        "chunk": min(1024, view["chunk"] or view["tokens"], view["tokens"]),
        "max_active": min(96, view["max_active"]),
    }
