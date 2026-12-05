"""Name -> class registries used by every pluggable family."""

class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._items = {}

    def register(self, name):
        def decorator(cls):
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = cls
            return cls

        return decorator

    def create(self, name, **kwargs):
        if name not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {', '.join(self.names())}")
        return self._items[name](**kwargs)

    def names(self):
        return sorted(self._items)
