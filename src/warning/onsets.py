"""Track new warning states for live notifications and playback navigation."""


class WarningOnsets:
    def __init__(self):
        self.active = set()
        self.counts = {"closed_eye": 0, "distraction": 0}

    def update(self, row):
        """Return newly warning channels. A placeholder cannot end a warning."""
        started = []
        for channel in self.counts:
            sample = row[channel]
            if sample is None:
                continue
            if sample["state"] != "warning":
                self.active.discard(channel)
            elif channel not in self.active:
                self.active.add(channel)
                self.counts[channel] += 1
                started.append(channel)
        return tuple(started)
