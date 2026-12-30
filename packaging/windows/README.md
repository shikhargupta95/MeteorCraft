# Windows x64 本地安装包

双击 `MeteorCraft-1.2.3-windows-x64.exe` 打开安装向导。点击「下一步」，输入安装路径或点「浏览」选择本地文件夹，再点击「安装」。向导会显示安装进度。若同一版本已安装，向导可在原位置修复。移动同一版本时，请先在 Windows「已安装的应用」中卸载。

使用项目锁定的 64 位 CPython 3.10.20。在项目根目录运行以下命令，每次冻结和构建均指定全新的输出路径。先用官方 Hugin 2026.0.0 MSI 的管理解包功能将原始文件展开至 `.cache/release-1.0-hugin-proof`，冻结程序会核对官方介质的 SHA-256 及所采用的每个 Hugin 文件。

```powershell
.\.venv\Scripts\python.exe -B packaging/windows/freeze.py dist/MeteorCraft-1.2.3
.\.venv\Scripts\python.exe -B dist/MeteorCraft-1.2.3/recipe/make_setup.py dist/MeteorCraft-1.2.3 dist/MeteorCraft-1.2.3-windows-x64.exe
```

冻结程序在核验通过后修改安装包内的 Hugin 与 Enblend 副本（内嵌清单加入 `activeCodePage=UTF-8`），使任意语言的路径可用；`.local` 中的原始文件不变。Windows 10 1903 之前的系统忽略该设置，行为与以前相同。源码运行时执行一次 `python meteor_align/tool_codepage.py`，即在 `.local/project-dependencies/hugin-2026-utf8` 生成同样修改过的副本并优先使用（相关测试会自动生成）；更新 Hugin 后请删除该目录重新生成。通过 `HUGIN_BIN` 或系统安装的 Hugin 不做修改。

测试构建可在 `freeze.py` 后加 `--rc N`（例如 `--rc 2`）：安装包显示为 `1.2.3-rc2`，拥有独立的产品代码，会替换已安装的同版本 rc 或正式版；之后的正式版同样会替换 rc。`make_setup.py` 会自动读取清单中的 rc，无需再传参数。

Beta 构建改用 `--beta N`（与 `--rc` 二选一）：安装包显示为 `1.2.3-beta1`，同样拥有独立的产品代码。MSI 只比较数字版本，因此同一版本内的 beta、rc 与正式版可以互相替换，安装器不会阻止以 beta 覆盖 rc；发布顺序（beta → rc → 正式版）由发布流程保证。

冻结清单覆盖已验收的工作区应用代码、运行资源、第三方依赖、独立解释器、启动程序和构建配方。EXE 将 MSI 作为资源嵌入。也可从已冻结目录复用同版本的 MSI，运行 `packaging/windows/make_setup.py` 并附加 `--msi <已有 MSI 路径>`。构建使用 Windows Installer、64 位 CPython 3.10 标准库和 .NET Framework 自带的 C# 编译器。

安装向导默认推荐当前用户的 Programs 目录。程序可在 Windows「已安装的应用」中卸载。运行数据存放在当前用户的 LocalAppData/MeteorCraft/Data 目录。
