"""Exercise the decoder, output projection, prefix cache and scheduler in one engine."""


def forward(module, *args, **kwargs):
    return module.forward(*args, **kwargs)


def cache(manager):
    return type(manager)


def order(view):
    return sorted(range(len(view)), key=lambda i: view[i][0] - view[i][2])


def plan(view):
    # Fill an opening wave from the profiled allocation. Keep decode requests at the front.
    rows = view["running"]
    if not view["waiting"] and all(done >= prompt for prompt, done in rows):
        return {}
    return {
        "order": sorted(range(len(rows)), key=lambda i: rows[i][1] < rows[i][0]),
        "tokens": view["token_capacity"] if not rows else view["tokens"],
        "chunk": view["token_capacity"] if not rows else min(1024, view["tokens"]),
        "max_active": view["slot_capacity"],
    }
