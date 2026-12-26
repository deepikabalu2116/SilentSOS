import math

def improve(f):
    pts = [(f[i], f[i + 1]) for i in range(0, 42, 2)]
    mx, my = pts[9]  # base of the middle finger
    size = math.hypot(mx, my) or 1.0
    ux, uy = mx / size, my / size
    # rotate so every hand points the same way
    rot = [((y * ux - x * uy) / size, (x * ux + y * uy) / size) for x, y in pts]
    # distances from the thumb tip (point 4) to the other fingers
    dist = [math.dist(rot[4], rot[i]) for i in (5, 6, 9, 10, 13, 14, 17, 18)]
    return [v for p in rot for v in p] + dist