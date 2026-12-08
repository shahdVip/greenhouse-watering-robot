"""Launcher.  python app.py [--plain | --styled]

DEFAULT_UI is the one-line switch between designs. The model (perceptron.py) and logic (core.py)
never change. To drop the styled design completely, delete ui_styled.py and theme.py."""
import sys

DEFAULT_UI = "styled"          # "styled" or "plain"


def pick_app():
    mode = DEFAULT_UI
    if "--plain" in sys.argv:
        mode = "plain"
    elif "--styled" in sys.argv:
        mode = "styled"
    if mode == "styled":
        try:
            from ui_styled import StyledApp
            return StyledApp
        except ImportError as ex:
            print(f"Styled UI unavailable ({ex}); using the plain UI. "
                  "Install it with: pip install customtkinter")
    from ui_plain import PlainApp
    return PlainApp


if __name__ == "__main__":
    pick_app()().mainloop()
