def __getattr__(name):
    # Lazy, so that chibi_asr.text and the data steps on Modal import without torch.
    if name in ("load", "Recognizer"):
        from . import infer
        return getattr(infer, name)
    raise AttributeError(f"module 'chibi_asr' has no attribute {name!r}")


__all__ = ["Recognizer", "load"]
