"""Ask before opening a project that points at another computer.

Merely checking whether \\\\host\\share exists makes Windows sign in to that host.
"""
import json
import re

from PyQt5 import QtWidgets

from meteor_align.i18n import tr

from ..application.project_package import _open_package
from .last_folder import _settings

_UNC = re.compile(r"^[\\/]{2}(?:[?.][\\/]UNC[\\/])?([^\\/?.][^\\/]*)", re.IGNORECASE)
_DEVICE = re.compile(r"^[\\/]{2}[?.][\\/](?![a-z]:|UNC[\\/]|Volume\{)([^\\/]+)", re.IGNORECASE)
_PTO_NAME = re.compile(r'n"([^"]*)"')
_KEY = "approved_network_hosts"


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.items():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _host(text):
    match = _UNC.match(text) or _DEVICE.match(text)  # e.g. \\?\GLOBALROOT can lead to another computer
    return match.group(1).lower() if match else None


def project_hosts(path):
    """Computers named by any path inside the package, other than the one holding it."""
    texts = []
    with _open_package(path) as (archive, document):
        texts.extend(_strings(document))
        for info in archive.infolist():
            name = info.filename.lower()
            if name.startswith("files/") and name.endswith(".json"):
                try:
                    texts.extend(_strings(json.loads(archive.read(info))))
                except (UnicodeError, ValueError):
                    pass  # interrupted tasks may leave incomplete output
            elif name.endswith(".pto"):
                texts.extend(_PTO_NAME.findall(archive.read(info).decode("utf-8", "replace")))
    return {host for text in texts if (host := _host(text))} - {_host(str(path))}


def may_open(parent, path):
    """True when there is nothing to ask, or the user agrees. An unreadable package is left to the opener."""
    try:
        hosts = project_hosts(path)
    except (OSError, ValueError):
        return True
    settings = _settings()
    approved = set(str(settings.value(_KEY, "")).split())
    if not hosts - approved:
        return True
    answer = QtWidgets.QMessageBox.question(
        parent, tr("连接网络位置"),
        tr("此工程引用了其他网络电脑上的文件：\n\n{hosts}\n\n打开工程会连接这些电脑，并可能向其发送你的 Windows 登录凭据。仅在认识并信任它们时继续。要打开吗？",
           hosts="\n".join(sorted(hosts - approved))),
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
    )
    if answer != QtWidgets.QMessageBox.Yes:
        return False
    settings.setValue(_KEY, " ".join(sorted(approved | hosts)))
    settings.sync()
    return True
