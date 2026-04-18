"""FFmpeg filter chain builder.

Builds FFmpeg -vf filter expressions as strings from reframe keyframes.
Note: FFmpeg is compiled without libfreetype/libass, so text/subtitle filters
are unavailable.  Captions are handled via Pillow-rendered PNG overlays using
the ``overlay`` filter.
"""

from __future__ import annotations

from reels_pipeline.models import CropKeyframe, ReframeResult


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _lerp_expr(
    t_var: str,
    kf_a: CropKeyframe,
    kf_b: CropKeyframe,
    attr: str,
) -> str:
    """Build a linear-interpolation sub-expression between two keyframes.

    Returns an FFmpeg expression fragment that linearly interpolates
    *attr* (one of ``"x"``, ``"y"``, ``"w"``, ``"h"``) from *kf_a* to
    *kf_b* based on the current time variable *t_var*.
    """
    va = getattr(kf_a, attr)
    vb = getattr(kf_b, attr)
    ta = kf_a.timestamp
    tb = kf_b.timestamp
    dt = tb - ta
    if dt <= 0 or va == vb:
        # No interpolation needed — return the destination value.
        return str(vb)
    # fraction = (t - ta) / dt
    # result   = va + fraction * (vb - va)
    return f"({va}+({vb}-{va})*({t_var}-{ta})/{dt})"


def _piecewise_expr(
    t_var: str,
    keyframes: list[CropKeyframe],
    attr: str,
) -> str:
    """Build a nested ``if(lt(…))`` piecewise expression across keyframes.

    For *n* keyframes the result has *n-1* interpolation segments wrapped in
    ``if(lt(t, …), …, …)`` conditionals, with the last segment as the else
    fall-through.
    """
    n = len(keyframes)
    if n == 0:
        raise ValueError("Cannot build expression from zero keyframes")
    if n == 1:
        return str(getattr(keyframes[0], attr))

    # Build from the tail so the expression is right-nested:
    #   if(lt(t,t1), lerp(kf0,kf1), if(lt(t,t2), lerp(kf1,kf2), ...))
    # Start with the last segment value (holds after the last keyframe).
    expr = str(getattr(keyframes[-1], attr))

    for i in range(n - 2, -1, -1):
        kf_a = keyframes[i]
        kf_b = keyframes[i + 1]
        lerp = _lerp_expr(t_var, kf_a, kf_b, attr)
        threshold = kf_b.timestamp
        expr = f"if(lt({t_var},{threshold}),{lerp},{expr})"

    return expr


# ---------------------------------------------------------------------------
# FilterChain class
# ---------------------------------------------------------------------------


class FilterChain:
    """Accumulates FFmpeg filter expressions and joins them with commas.

    Usage::

        chain = FilterChain()
        chain.add(crop_filter(reframe))
        chain.add(scale_filter(1080, 1920))
        chain.add(fps_filter(30))
        ffmpeg_vf = str(chain)   # "crop=...,scale=1080:1920,fps=30"
    """

    def __init__(self) -> None:
        self._filters: list[str] = []

    def add(self, expr: str) -> FilterChain:
        """Append a filter expression and return *self* for chaining."""
        if expr:
            self._filters.append(expr)
        return self

    def build(self) -> str:
        """Return the comma-separated filter chain string."""
        return ",".join(self._filters)

    def __str__(self) -> str:  # noqa: D105
        return self.build()

    def __len__(self) -> int:  # noqa: D105
        return len(self._filters)


# ---------------------------------------------------------------------------
# Public filter constructors
# ---------------------------------------------------------------------------


def crop_filter(reframe: ReframeResult) -> str:
    """Build a ``crop=…`` filter string from *reframe* keyframes.

    * **No keyframes** — centre-crop the source to the first keyframe's
      ``w``/``h`` (falling back to output dimensions).
    * **One keyframe** — static crop at that position.
    * **All keyframes identical** — static crop (avoids expression commas).
    * **Multiple varying keyframes** — piecewise linear interpolation
      using ``'`` to escape commas in the expression.
    """
    keyframes = reframe.keyframes

    if not keyframes:
        w = reframe.output_width
        h = reframe.output_height
        aspect = w / h
        if reframe.source_width / reframe.source_height > aspect:
            crop_h = reframe.source_height
            crop_w = int(crop_h * aspect)
        else:
            crop_w = reframe.source_width
            crop_h = int(crop_w / aspect)
        x = (reframe.source_width - crop_w) // 2
        y = (reframe.source_height - crop_h) // 2
        return f"crop={crop_w}:{crop_h}:{x}:{y}"

    # Check if crop is a no-op (all keyframes same as source).
    kf0 = keyframes[0]
    if kf0.w == reframe.source_width and kf0.h == reframe.source_height and kf0.x == 0 and kf0.y == 0:
        all_same = all(kf.w == kf0.w and kf.h == kf0.h and kf.x == 0 and kf.y == 0 for kf in keyframes)
        if all_same:
            return ""  # No crop needed

    if len(keyframes) == 1:
        return f"crop={kf0.w}:{kf0.h}:{kf0.x}:{kf0.y}"

    # Check if all keyframes are identical (static crop, no animation).
    all_identical = all(
        kf.w == kf0.w and kf.h == kf0.h and kf.x == kf0.x and kf.y == kf0.y
        for kf in keyframes
    )
    if all_identical:
        return f"crop={kf0.w}:{kf0.h}:{kf0.x}:{kf0.y}"

    # Multiple varying keyframes — build piecewise expressions.
    # FFmpeg uses commas both in expressions and to separate filters,
    # so we must escape commas within the crop expression using \,
    t = "t"
    w_expr = _piecewise_expr(t, keyframes, "w")
    h_expr = _piecewise_expr(t, keyframes, "h")
    x_expr = _piecewise_expr(t, keyframes, "x")
    y_expr = _piecewise_expr(t, keyframes, "y")
    raw = f"crop={w_expr}:{h_expr}:{x_expr}:{y_expr}"
    # Escape commas so FFmpeg doesn't split the filter chain here
    return raw.replace(",", "\\,")


def scale_filter(width: int, height: int) -> str:
    """Return a ``scale=W:H`` filter string, e.g. ``scale=1080:1920``."""
    return f"scale={width}:{height}"


def overlay_filter(x: int = 0, y: int = 0) -> str:
    """Return an ``overlay`` filter for compositing a caption layer.

    Parameters
    ----------
    x:
        Horizontal offset for the overlay.  ``0`` centres horizontally
        using ``(W-w)/2``.
    y:
        Vertical offset for the overlay.  ``0`` centres vertically
        using ``(H-h)/2``.
    """
    x_expr = str(x) if x != 0 else "(W-w)/2"
    y_expr = str(y) if y != 0 else "(H-h)/2"
    return f"overlay={x_expr}:{y_expr}"


def fps_filter(fps: int) -> str:
    """Return an ``fps=N`` filter string."""
    return f"fps={fps}"


def build_reframe_chain(reframe: ReframeResult, fps: int | None = None) -> str:
    """Combine crop + scale (+ optional fps) into a comma-separated chain.

    The returned string is ready for the ``-vf`` argument, e.g.::

        crop=…,scale=1080:1920,fps=30
    """
    chain = FilterChain()
    chain.add(crop_filter(reframe))
    chain.add(scale_filter(reframe.output_width, reframe.output_height))
    if fps is not None:
        chain.add(fps_filter(fps))
    return chain.build()
