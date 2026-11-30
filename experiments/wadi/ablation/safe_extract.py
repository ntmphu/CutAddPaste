"""Safe extraction of the embedded payload tar.gz archive.

Copied verbatim into the Kaggle notebook so notebook extraction and unit tests
execute identical path-safety validation.
"""
import os
import tarfile
from pathlib import PurePosixPath


class UnsafeMemberError(ValueError):
    """Raised when a tar archive member attempts path traversal or uses unsafe types."""


def _member_parts(name):
    return PurePosixPath(name.replace("\\", "/")).parts


def check_member(member, dest_real):
    """Validate a single TarInfo member against destination directory ``dest_real``."""
    name = member.name
    if not name:
        raise UnsafeMemberError("empty member name rejected")
    if name.startswith(("/", "\\")) or os.path.isabs(name) or (len(name) > 1 and name[1] == ":"):
        raise UnsafeMemberError("absolute path rejected: %r" % name)
    parts = _member_parts(name)
    if ".." in parts:
        raise UnsafeMemberError("'..' component rejected: %r" % name)
    if member.issym() or member.islnk():
        raise UnsafeMemberError("link member rejected: %r" % name)
    if not (member.isfile() or member.isdir()):
        raise UnsafeMemberError("non-regular member rejected: %r" % name)
    target = os.path.realpath(os.path.join(dest_real, *parts))
    if target != dest_real and not target.startswith(dest_real + os.sep):
        raise UnsafeMemberError("member escapes destination: %r" % name)


def safe_extract(tf, dest, force_manual=False):
    """Validate every member of ``tf`` before writing any file into ``dest``."""
    dest_real = os.path.realpath(str(dest))
    os.makedirs(dest_real, exist_ok=True)
    members = tf.getmembers()
    for member in members:
        check_member(member, dest_real)
    if not force_manual and hasattr(tarfile, "data_filter"):
        tf.extractall(path=dest_real, members=members, filter="data")
        return [m.name for m in members]
    for member in members:
        target = os.path.join(dest_real, *_member_parts(member.name))
        if member.isdir():
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        src = tf.extractfile(member)
        with open(target, "wb") as fh:
            fh.write(src.read())
    return [m.name for m in members]
