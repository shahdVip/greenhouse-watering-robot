"""Design tokens for the styled UI. Change colours/fonts here only."""

# surfaces
BG = "#1F3D14"           # app background (deep forest green)
BG_DEEP = "#17300E"
PANEL = "#F4F1EA"        # big cream panel
CARD = "#FCFBF7"         # white-ish cards
SUB = "#F6F3EB"          # inner sub-cards
LINE = "#E7E1D2"         # borders, dividers, bar track

# text
INK = "#1F2A17"
MUTED = "#8A8F7C"
SUBTITLE = "#A8CDBD"     # subtitle under the app title

# actions
GREEN = "#2F5A22"
GREEN_HOVER = "#264B1B"
BLUE = "#0B84C6"
BLUE_HOVER = "#0A72AB"
SPROUT = "#7FCB3D"

# header
BADGE = "#2B5220"
BADGE_EDGE = "#3E6B2E"
TABS_BG = "#27451B"
TABS_EDGE = "#3A5A2B"
TAB_TEXT = "#B9D1A8"

# status pills
WARN_BG, WARN_TEXT = "#FFF1B8", "#7A5B00"
OK_BG, OK_TEXT = "#D7ECC6", "#2F5A22"
GRAY_BG, GRAY_TEXT = "#EAE6DA", "#6B705F"

# preset chips: (background, border, text)
CHIP_HOT = ("#FFF4C9", "#F0D067", "#7A5B00")
CHIP_FRESH = ("#E4F0DA", "#BFD7AE", "#2F5A22")
CHIP_MILD = ("#EEEAE0", "#D9D3C3", "#4A4F40")

# feature icons
ICON_DROP = "#1E88C8"
ICON_TEMP = "#D98A1B"
ICON_CLOCK = "#3F6B2A"

# result area
WATER, WATER_BG = "#0B84C6", "#DCEEF8"
SKIP, SKIP_BG = "#2F5A22", "#E1EDD6"
ERROR, ERROR_BG = "#B3472E", "#F3DDD5"
IDLE_EDGE = "#CFC8B4"

FONT = "Helvetica"       # swap for any installed sans font
FONT_MONO = "Courier"    # used for ranges / epochs


def mix(c1, c2, t):
    """Blend hex colour c1 toward c2 by t (0..1)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))
