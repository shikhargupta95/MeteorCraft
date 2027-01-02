"""Read-only material jobs. Session changes always happen on the GUI thread."""

from meteor_align.i18n import tr
from meteor_align import raw_frames, raw_input, raw_workspace
import os
from pathlib import Path
from threading import Event

from PyQt5 import QtCore, QtGui


class MaterialScanThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    # (raws to develop, bytes needed): answered by setting space_answered, after `cancelled` to decline.
    space_requested = QtCore.pyqtSignal(object, object)

    def __init__(self, session, paths, purpose, token, parent=None, *, folder=None, skipped=()):
        super().__init__(parent)
        self.session = session
        self.paths = tuple(paths)
        self.purpose = purpose
        self.token = token
        self.cancelled = Event()
        self.result = None
        self.error = ""
        self.folder = folder  # set when the batch has camera raws
        self.skipped = tuple(skipped)
        self.space_answered = Event()
        # Only meteor frames may be stored smaller; a base or Hα photo is always 16-bit.
        self.encoding = raw_workspace.meteor_encoding() if purpose == "meteor" else raw_input.TIFF16
        self.known = {os.path.normcase(row["original_path"]): row["path"]
                      for row in (session.project or {}).get("sources", []) if row.get("original_path")} if folder else {}

    def _in_project(self, raw):
        """The TIFF the project already has for `raw`, if it will do: re-importing must not develop another."""
        path = self.known.get(os.path.normcase(raw))
        if (path and raw_input.made_from(path, raw)
                and (self.purpose == "meteor" or not raw_input.is_jpeg_frame(path))):
            return path
        return None

    def run(self):
        try:
            options = {"allow_ha": True} if self.purpose == "ha" else {}
            paths, raws, failed = self._develop() if self.folder else (self.paths, {}, [])
            result = self.session.scan_materials(
                paths, progress=self.progress.emit,
                cancelled=self.cancelled.is_set, **options,
            )
            for item in list(result["items"]):
                if raw_frames.is_hollow(item["path"]):  # it has no pixels, and no raw of its own to rebuild them
                    result["items"].remove(item)
                    result["issues"].append({"path": item["path"], "reason": raw_frames.emptied_message()})
                    continue
                if raw := raws.get(os.path.normcase(item["path"])):
                    item["original_path"] = raw
            for issue in result["issues"]:
                issue["path"] = raws.get(os.path.normcase(issue["path"]), issue["path"])
            result["issues"] = [*self.skipped, *failed, *result["issues"]]
            self.result = result
        except Exception as error:
            self.error = str(error)

    def _develop(self):
        """Develop the raws: (paths to scan, {developed TIFF: raw}, issues)."""
        batch = [str(Path(path).resolve()) if raw_input.needs_tiff(path) else path
                 for path in self.paths]
        raws = [path for path in batch if raw_input.needs_tiff(path)]
        usable, failed, developed = [], [], {}
        for raw in raws:
            if path := self._in_project(raw):
                developed[os.path.normcase(raw)] = path
        raws = [raw for raw in raws if os.path.normcase(raw) not in developed]
        for index, raw in enumerate(raws, 1):
            if self.cancelled.is_set():
                break
            try:
                usable.append((raw, raw_input.raw_info(raw)))
            except (OSError, ValueError) as error:
                usable.append((raw, error))  # only matters if it still has to be developed
            self.progress.emit(index, len(raws), tr("正在读取原照片"))
        while not self.cancelled.is_set():
            folder = self.folder
            pending = []
            for raw, info in list(usable):
                if self.cancelled.is_set():
                    return (), {}, failed
                try:
                    if not raw_input.is_current(raw, folder, encoding=self.encoding):
                        if isinstance(info, Exception):
                            raise info
                        pending.append(info)
                except (OSError, ValueError) as error:
                    usable.remove((raw, info))
                    failed.append({"path": raw, "reason": str(error)})
            if not pending:
                break
            self.space_answered.clear()
            self.space_requested.emit(
                len(pending), sum(raw_input.estimated_bytes(info, self.encoding) for info in pending))
            while not self.space_answered.wait(.1) and not self.cancelled.is_set():
                pass
            if self.folder == folder:  # else it was changed in the dialog: what is developed there differs
                break
        if usable and not self.cancelled.is_set():
            for row in raw_input.develop([raw for raw, _ in usable], self.folder,
                                         self.progress.emit, self.cancelled.is_set, encoding=self.encoding):
                if "error" in row:
                    failed.append({"path": row["raw"], "reason": row["error"]})
                else:
                    developed[os.path.normcase(row["raw"])] = str(Path(row["path"]).resolve())
        paths, origins = [], {}
        for path in batch:
            if not raw_input.needs_tiff(path):
                paths.append(path)
            elif tiff := developed.get(os.path.normcase(path)):
                paths.append(tiff)
                origins[os.path.normcase(tiff)] = path
        return paths, origins, failed


class MaterialPreviewThread(QtCore.QThread):
    def __init__(self, session, request, parent=None):
        super().__init__(parent)
        self.session = session
        self.request = request
        self.image = None
        self.error = ""

    def run(self):
        try:
            pixels = self.session.read_material_preview(self.request[2])
            height, width, channels = pixels.shape
            if channels != 3 or str(pixels.dtype) != "uint8":
                raise ValueError(tr("预览必须为 8 位 RGB 图像。"))
            # Own the pixels after the numpy array leaves the worker's scope.
            self.image = QtGui.QImage(
                pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format_RGB888,
            ).copy()
        except Exception as error:
            self.error = tr("无法读取预览：{error}", error=error)
