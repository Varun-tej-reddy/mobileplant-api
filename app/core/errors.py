class ImageError(ValueError):
    """A decoding or size failure safe to describe to the caller."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
