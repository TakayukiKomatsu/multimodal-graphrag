"""Domain enumerations."""

from enum import Enum


class Modality(str, Enum):
    """Content modality types."""

    TEXT = "text"
    PDF = "pdf"
    IMAGE = "image"
    AUDIO = "audio"
    WEB = "web"
