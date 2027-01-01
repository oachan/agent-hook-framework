"""Recognize whole files by their structure, so that text with the first bytes of a file does not pass as one."""

import re
from zlib import crc32

_PDF_END = re.compile(rb"startxref\s+(\d{1,12})\s+%%EOF\s*\Z")
_PDF_TABLE = re.compile(rb"\s*(?:xref\s|\d+ \d+ obj)")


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
    position, framed = 2, False
    while data[position] == 0xFF and data[position + 1] != 0xDA:  # The picture starts after its tables and its frame.
        framed = framed or data[position + 1] in range(0xC0, 0xD0) and data[position + 1] not in (0xC4, 0xC8, 0xCC)
        position += 2 + _number(data, position + 2, 2)
    return (
        framed and data[position] == 0xFF and _number(data, position + 2, 2) == 6 + 2 * data[position + 4]
        and data.rstrip(b"\0\r\n").endswith(b"\xff\xd9")
    )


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
    position, names = 12, []
    while position < len(data):
        names.append(data[position:position + 4])
        size = _number(data, position + 4, order="little")
        position += 8 + size + size % 2
    if position - len(data) not in (0, 1):  # The last byte only fills up, and may be missing.
        return False
    return data[8:12] == b"WEBP" and names[0] in (b"VP8 ", b"VP8L", b"VP8X") or (
        data[8:12] == b"WAVE" and b"fmt " in names and b"data" in names
    )


def _pdf(data: bytes) -> bool:
    end = _PDF_END.search(data, max(0, len(data) - 100))
    return end is not None and _PDF_TABLE.match(data, int(end[1])) is not None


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
    (b"\x89PNG\r\n\x1a\n", _png), (b"\xff\xd8\xff", _jpeg), (b"GIF8", _gif), (b"RIFF", _riff), (b"%PDF-", _pdf),
    (b"PK\x03\x04", _zip), (b"OggS", _ogg),
)
