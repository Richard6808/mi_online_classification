from __future__ import annotations

import os
import sys
from pathlib import Path


def main():
    try:
        import PyQt5
        platform_plugins = Path(PyQt5.__file__).parent / "Qt5" / "plugins" / "platforms"
        if (platform_plugins / "qwindows.dll").is_file():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platform_plugins)
        from PyQt5 import QtWidgets
    except ImportError as exc:
        raise SystemExit("PyQt5 is required to launch the acquisition GUI") from exc
    from src.ui.acquisition_window import AcquisitionWindow

    app = QtWidgets.QApplication(sys.argv)
    window = AcquisitionWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
