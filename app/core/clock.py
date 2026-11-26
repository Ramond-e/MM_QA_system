"""Virtual clock in days, used to replay forgetting."""


class Clock:
    def __init__(self):
        self.t = 0.0

    @property
    def now(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)

    def reset(self):
        self.t = 0.0
