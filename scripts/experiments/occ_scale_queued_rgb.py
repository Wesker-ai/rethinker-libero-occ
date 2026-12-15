"""Shared LIBERO-Occ helpers from the occ_scale_queued_rgb experiments."""


class QueuedRGB:
    """Keep native sensor and physics timing; always render observations entering a policy."""

    def __init__(self, sim, raw_camera_keys):
        # Install after initialize and before the native dummy steps populate the RGB cache.
        self.sim = sim
        self.render_next = True
        self._cache = {}
        self._cameras = {key.removesuffix("_image") for key in raw_camera_keys}
        self._render = sim.render
        self.skipped = 0
        sim.render = self._render_if_needed

    def _render_if_needed(self, *args, **kwargs):
        if (
            args
            or set(kwargs) != {"camera_name", "width", "height", "depth"}
            or kwargs["camera_name"] not in self._cameras
            or kwargs["depth"] is not False
        ):
            return self._render(*args, **kwargs)
        key = (kwargs["camera_name"], kwargs["width"], kwargs["height"])
        if not self.render_next and key in self._cache:
            self.skipped += 1
            return self._cache[key]
        frame = self._render(*args, **kwargs)
        self._cache[key] = frame
        return frame

    def close(self):
        self.sim.render = self._render
        self._cache.clear()
