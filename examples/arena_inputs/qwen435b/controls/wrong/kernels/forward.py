"""A negative node control that scales the MLP result or its routed contribution."""


def forward(module, *args, **kwargs):
    """Deliberately scale the answer; interface smoke passes but audit must fail."""
    out = module.forward(*args, **kwargs)
    if hasattr(out, "routed"):
        out.routed = out.routed * 1.5
        return out
    return out._replace(rows=out.rows * 1.5) if hasattr(out, "_replace") else out * 1.5
