"""Recognize whole files by their structure, so that text with the first bytes of a file does not pass as one."""

import re
from zlib import crc32

_PDF = re.compile(rb"%PDF-\d\.\d.*startxref\s+\d+\s+%%EOF\s*\Z", re.DOTALL)


def is_file(data: bytes) -> bool:
    """Whether the data is a whole file of a kind that models read.

    PNG, JPEG, GIF, WebP, PDF, Office (ZIP), WAV, Ogg, and MP4 with its relatives. Lengths and marks inside must fit up
    to the end, but the picture or sound is not decoded. MP3, FLAC, and WebM do not tell where they end.
    """
    try:
        for start, whole in _KINDS:
            if data.startswith(start) and whole(data):
                return True
        return data[4:8] == b"ftyp" and _mp4(data)
    except IndexError:  # It ends too early.
        return False


def _number(data: bytes, start: int, length: int = 4, order: str = "big") -> int:
    part = data[start:start + length]
    if len(part) < length:
        raise IndexError
    return int.from_bytes(part, order)


def _ends(data: bytes, position: int) -> bool:
    return not data[position:].strip(b"\0\r\n")


def _png(data: bytes) -> bool:
    position = 8
    if data[12:16] != b"IHDR":
        return False
    while True:
        end = position + 8 + _number(data, position)
        if _number(data, end) != crc32(data[position + 4:end]):
            return False
        if data[position + 4:position + 8] == b"IEND":
            return _ends(data, end + 4)
        position = end + 4


def _jpeg(data: bytes) -> bool:
    position = 2
    while data[position] == 0xFF and data[position + 1] != 0xDA:  # The picture starts after its tables.
        position += 2 + _number(data, position + 2, 2)
    return data[position] == 0xFF and data.rstrip(b"\0\r\n").endswith(b"\xff\xd9")


def _gif(data: bytes) -> bool:
    def colors(flags: int) -> int:
        return 3 * 2 ** (flags % 8 + 1) if flags & 0x80 else 0

    if data[3:6] not in (b"87a", b"89a"):
        return False
    position = 13 + colors(data[10])
    while data[position] != 0x3B:
        if data[position] == 0x21:
            position += 2
        elif data[position] == 0x2C:
            position += 11 + colors(data[position + 9])
        else:
            return False
        while data[position]:
            position += 1 + data[position]
        position += 1
    return _ends(data, position + 1)


def _riff(data: bytes) -> bool:
    return data[8:12] in (b"WAVE", b"WEBP") and _number(data, 4, order="little") + 8 in (len(data), len(data) + 1, len(data) - 1)


def _zip(data: bytes) -> bool:
    end = data.rfind(b"PK\x05\x06")
    return end >= 0 and _number(data, end + 12, order="little") + _number(data, end + 16, order="little") == end and (
        end + 22 + _number(data, end + 20, 2, "little") == len(data)
    )


def _ogg(data: bytes) -> bool:
    position = 0
    while position < len(data):
        if data[position:position + 5] != b"OggS\0":
            return False
        sizes = data[position + 27:position + 27 + data[position + 26]]
        position += 27 + len(sizes) + sum(sizes)
    return position == len(data)


def _mp4(data: bytes) -> bool:
    position = 0
    while position < len(data):
        size = _number(data, position)
        if size == 1:
            size = _number(data, position + 8, 8)
        elif size == 0 and data[position + 4:position + 8] == b"mdat":  # Up to the end.
            size = len(data) - position
        if size < 8:
            return False
        position += size
    return position == len(data)


_KINDS = (
    (b"\x89PNG\r\n\x1a\n", _png), (b"\xff\xd8\xff", _jpeg), (b"GIF8", _gif), (b"RIFF", _riff), (b"%PDF-", _PDF.match),
    (b"PK\x03\x04", _zip), (b"OggS", _ogg),
)
