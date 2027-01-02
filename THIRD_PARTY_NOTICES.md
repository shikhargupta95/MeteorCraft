| 第三方项目与数据 | 许可证 |
| --- | --- |
| Hugin、Enblend | GPL-2.0-or-later |
| Qt、PyQt5、SEP | LGPL v3 / GPL v3 |
| ESA Hipparcos 星表 | CC BY-NC 3.0 IGO |
| OpenCV、tetra3 | Apache-2.0 |
| LibRaw（随 rawpy 分发） | LGPL v2.1 / CDDL 1.0 |
| rawpy | MIT |
| HoshinoPanoAssistant（随附源码 hgmeteor） | 未找到许可证声明 |
| skyseg、ONNX Runtime、astroalign、Pillow | MIT |
| NumPy、SciPy、tifffile、imagecodecs | BSD-3-Clause |

安装包中的 Hugin、Enblend 程序经 MeteorCraft 修改（2026-12）：官方文件核验通过后，在各程序的内嵌清单中加入 `activeCodePage=UTF-8`，使任意语言的文件夹名和文件名可用（Windows 10 1903 及以上生效）。程序代码未改动，修改方法见 `meteor_align/tool_codepage.py`。

---

感谢以上开源项目、科研机构与社区维护者的无私分享与持续贡献，正是这些优秀的底层工具与星表数据，让 MeteorCraft 的星空拼接与流星合成得以实现。
