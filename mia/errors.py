"""MIA's deliberate refusal errors, marked so they are never swallowed."""


class MiaRefusal(Exception):
    """Marker for deliberate MIA refusals; continuing would silently capture nothing."""


class MiaConfigurationError(MiaRefusal, RuntimeError):
    """A configuration MIA does not support, detected at config or install time."""


class MiaRequestError(MiaRefusal, ValueError):
    """A request MIA refuses because of what it asks for: a ValueError, so vLLM answers HTTP 400, not 500."""


class MiaSizingError(MiaRefusal, ValueError):
    """A capture aperture that cannot be sized as asked."""



class MiaDeliveryError(MiaRefusal, RuntimeError):
    """A request's captured data could not be made retrievable, so the request is not complete."""
