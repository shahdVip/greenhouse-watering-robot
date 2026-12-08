"""Small anti-aliased line icons drawn with Pillow (design layer, used by ui_styled only)."""
import math

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

SS = 8   # supersampling factor for smooth edges


def render(kind, size=20, color="#ffffff"):
    n = size * SS
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    w = max(2, int(n * 0.09))

    def P(x, y):
        return (x * n, y * n)

    def line(pts, width=w):
        d.line([P(*p) for p in pts], fill=color, width=width, joint="curve")
        for p in (pts[0], pts[-1]):          # round caps
            x, y = P(*p)
            d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=color)

    if kind == "play":
        line([(.32, .2), (.32, .8), (.78, .5), (.32, .2)])
    elif kind == "drop":
        cx, cy, r = .5, .63, .27
        pts = [(.5, .1)] + [(cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t)))
                            for t in range(200, -21, -6)] + [(.5, .1)]
        line(pts)
    elif kind == "thermo":
        d.rounded_rectangle([.41 * n, .08 * n, .59 * n, .66 * n], radius=.09 * n, fill=color)
        d.ellipse([.31 * n, .55 * n, .69 * n, .93 * n], fill=color)
    elif kind == "clock":
        d.ellipse([.1 * n, .1 * n, .9 * n, .9 * n], outline=color, width=w)
        line([(.5, .3), (.5, .5), (.65, .6)])
    elif kind == "sprout":
        line([(.5, .9), (.5, .42)], width=int(w * 1.2))
        d.polygon([P(.5, .62), P(.2, .56), P(.14, .26), P(.46, .34)], fill=color)
        d.polygon([P(.5, .5), P(.8, .44), P(.88, .14), P(.54, .24)], fill=color)
    elif kind == "x":
        line([(.28, .28), (.72, .72)])
        line([(.28, .72), (.72, .28)])
    elif kind == "sun":
        d.ellipse([.34 * n, .34 * n, .66 * n, .66 * n], outline=color, width=w)
        for k in range(8):
            a = math.radians(k * 45)
            line([(.5 + .27 * math.cos(a), .5 + .27 * math.sin(a)),
                  (.5 + .42 * math.cos(a), .5 + .42 * math.sin(a))], width=int(w * .9))
    elif kind == "map":
        line([(.1, .25), (.35, .15), (.65, .25), (.9, .15), (.9, .75), (.65, .85),
              (.35, .75), (.1, .85), (.1, .25)])
        line([(.35, .15), (.35, .75)])
        line([(.65, .25), (.65, .85)])
    return im.resize((size, size), Image.LANCZOS)


def icon(kind, size=20, color="#ffffff"):
    """CTkImage for buttons and labels."""
    img = render(kind, size, color)
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))


def photo(kind, size=20, color="#ffffff"):
    """PhotoImage for tk.Canvas (keep a reference!)."""
    return ImageTk.PhotoImage(render(kind, size, color))
