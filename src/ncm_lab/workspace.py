from __future__ import annotations

import difflib
import errno
import json
import os
import secrets
import stat
from pathlib import Path

ALLOWED_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
MAX_PATH_BYTES = 240
MAX_FILE_BYTES = 4 * 1024
MAX_READ_BYTES = 128
MAX_LIST_ENTRIES = 64
MAX_TOOL_OUTPUT_BYTES = 192
MAX_DIFF_BYTES = 128
MAX_SNAPSHOT_FILES = 128
MAX_SNAPSHOT_BYTES = 1024 * 1024
MAX_SCAN_ENTRIES = 256
MAX_DIRECTORY_DEPTH = 6


class Workspace:
    """Bounded text-file access rooted at one explicitly selected directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("workspace root must be a directory")
        self._baseline, self._baseline_complete = self._snapshot()

    def list_files(self) -> dict[str, object]:
        files: list[str] = []
        paths, truncated = self._workspace_files()
        for relative_path in paths:
            candidate = [*files, relative_path]
            if (
                len(candidate) > MAX_LIST_ENTRIES
                or len(json.dumps(candidate, ensure_ascii=False).encode("utf-8"))
                > MAX_TOOL_OUTPUT_BYTES
            ):
                truncated = True
                break
            files.append(relative_path)
        return {"files": files, "truncated": truncated}

    def read_file(self, relative_path: object) -> dict[str, object]:
        data = self.read_bytes(relative_path)
        if isinstance(data, dict):
            return data
        try:
            truncated = len(data) > MAX_READ_BYTES
            content = data[:MAX_READ_BYTES].decode("utf-8", errors="ignore")
        except UnicodeDecodeError:
            return {"error": "file_not_utf8"}
        parts = self._path_parts(relative_path)
        assert isinstance(parts, list)
        return {
            "path": "/".join(parts),
            "content": content,
            "truncated": truncated,
        }

    def read_bytes(self, relative_path: object) -> bytes | dict[str, str]:
        parts = self._path_parts(relative_path)
        if isinstance(parts, dict):
            return parts
        try:
            data = self._read_bytes(parts)
        except OSError as error:
            return {"error": self._error_code(error)}
        if len(data) > MAX_FILE_BYTES:
            return {"error": "file_too_large"}
        return data

    def write_file(self, relative_path: object, content: object) -> dict[str, object]:
        parts = self._path_parts(relative_path)
        if isinstance(parts, dict):
            return parts
        if not isinstance(content, str):
            return {"error": "content_must_be_text"}
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            return {"error": "file_too_large"}
        try:
            self._write_bytes(parts, data)
        except OSError as error:
            return {"error": self._error_code(error)}
        return {"written": True, "path": "/".join(parts), "bytes": len(data)}

    def inspect_diff(self, relative_path: object) -> dict[str, object]:
        parts = self._path_parts(relative_path)
        if isinstance(parts, dict):
            return parts
        if not self._baseline_complete:
            return {"error": "workspace_snapshot_incomplete"}
        key = "/".join(parts)
        try:
            current = self._read_bytes(parts).decode("utf-8")
        except FileNotFoundError:
            current = ""
        except UnicodeDecodeError:
            return {"error": "file_not_utf8"}
        except OSError as error:
            if error.errno == errno.ENOENT:
                current = ""
            else:
                return {"error": self._error_code(error)}

        original = self._baseline.get(key, "")
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                current.splitlines(keepends=True),
                fromfile=f"a/{key}",
                tofile=f"b/{key}",
            )
        )
        if len(diff.encode("utf-8")) > MAX_DIFF_BYTES:
            diff = (
                diff.encode("utf-8")[:MAX_DIFF_BYTES]
                .decode("utf-8", errors="ignore")
            )
            return {"path": key, "diff": diff, "truncated": True}
        return {"path": key, "diff": diff or "No changes.", "truncated": False}

    def _path_parts(self, value: object) -> list[str] | dict[str, str]:
        if not isinstance(value, str) or not value:
            return {"error": "path_must_be_relative_text"}
        if len(value.encode("utf-8")) > MAX_PATH_BYTES:
            return {"error": "path_too_long"}
        if "\x00" in value or "\\" in value or value.startswith("/"):
            return {"error": "path_outside_workspace"}
        parts = value.split("/")
        if any(part in {"", ".", ".."} or part.startswith(".") for part in parts):
            return {"error": "path_outside_workspace"}
        if Path(parts[-1]).suffix.lower() not in ALLOWED_SUFFIXES:
            return {"error": "file_type_not_allowed"}
        return parts

    def _open_parent(self, parts: list[str]) -> tuple[int, str]:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        current_fd = os.open(self.root, flags)
        try:
            for component in parts[:-1]:
                next_fd = os.open(component, flags, dir_fd=current_fd)
                os.close(current_fd)
                current_fd = next_fd
        except BaseException:
            os.close(current_fd)
            raise
        return current_fd, parts[-1]

    def _read_bytes(self, parts: list[str]) -> bytes:
        parent_fd, filename = self._open_parent(parts)
        try:
            flags = (
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            file_fd = os.open(filename, flags, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
        try:
            if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
            with os.fdopen(file_fd, "rb") as stream:
                file_fd = -1
                return stream.read(MAX_FILE_BYTES + 1)
        finally:
            if file_fd >= 0:
                os.close(file_fd)

    def _write_bytes(self, parts: list[str], data: bytes) -> None:
        parent_fd, filename = self._open_parent(parts)
        temporary = f".ncm-{secrets.token_hex(12)}.tmp"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            try:
                existing = os.stat(
                    filename, dir_fd=parent_fd, follow_symlinks=False
                )
            except FileNotFoundError:
                existing = None
            if existing is not None and not stat.S_ISREG(existing.st_mode):
                raise OSError(errno.ELOOP, "target is not a regular file")
            temporary_fd = os.open(temporary, flags, 0o600, dir_fd=parent_fd)
            try:
                if not stat.S_ISREG(os.fstat(temporary_fd).st_mode):
                    raise OSError(errno.EINVAL, "not a regular file")
                with os.fdopen(temporary_fd, "wb") as stream:
                    temporary_fd = -1
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            finally:
                if temporary_fd >= 0:
                    os.close(temporary_fd)
            os.replace(
                temporary,
                filename,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=parent_fd)
            except OSError:
                pass
            raise
        finally:
            os.close(parent_fd)

    def _snapshot(self) -> tuple[dict[str, str], bool]:
        snapshot: dict[str, str] = {}
        total_bytes = 0
        files, truncated = self._workspace_files()
        if truncated or len(files) > MAX_SNAPSHOT_FILES:
            return snapshot, False
        for relative_path in files:
            parts = relative_path.split("/")
            try:
                data = self._read_bytes(parts)
                if len(data) > MAX_FILE_BYTES:
                    return snapshot, False
                total_bytes += len(data)
                if total_bytes > MAX_SNAPSHOT_BYTES:
                    return snapshot, False
                snapshot[relative_path] = data.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                return snapshot, False
            if len(snapshot) > MAX_SNAPSHOT_FILES:
                return snapshot, False
        return snapshot, True

    def _workspace_files(self) -> tuple[list[str], bool]:
        files: list[str] = []
        scanned = 0
        truncated = False
        for directory, dirnames, filenames in os.walk(self.root, followlinks=False):
            base = Path(directory)
            depth = len(base.relative_to(self.root).parts)
            filenames = sorted(filenames)
            safe_dirs = sorted(
                name
                for name in dirnames
                if not name.startswith(".")
                and not (base / name).is_symlink()
            )
            if depth >= MAX_DIRECTORY_DEPTH and safe_dirs:
                truncated = True
                safe_dirs = []
            dirnames[:] = safe_dirs

            remaining = MAX_SCAN_ENTRIES - scanned
            if remaining <= 0:
                truncated = True
                break
            scanned += len(safe_dirs) + len(filenames)
            if scanned > MAX_SCAN_ENTRIES:
                filenames = filenames[: max(0, remaining - len(safe_dirs))]
                truncated = True
            for name in sorted(filenames):
                path = base / name
                if name.startswith(".") or path.suffix.lower() not in ALLOWED_SUFFIXES:
                    continue
                try:
                    if not stat.S_ISREG(path.lstat().st_mode):
                        continue
                except OSError:
                    continue
                files.append(path.relative_to(self.root).as_posix())
                if len(files) > MAX_SNAPSHOT_FILES:
                    truncated = True
                    return files, truncated
            if truncated and scanned >= MAX_SCAN_ENTRIES:
                break
        return files, truncated

    @staticmethod
    def _error_code(error: OSError) -> str:
        if error.errno in {errno.ELOOP, errno.ENOTDIR}:
            return "path_outside_workspace"
        if error.errno == errno.ENOENT:
            return "file_not_found"
        if error.errno == errno.EFBIG:
            return "file_too_large"
        return "file_access_failed"
