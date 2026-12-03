"""Live drawing demo: scribble a digit with the mouse, watch it guess.

Run:  python draw.py   (after you've trained -- needs models/mnist_weights.npz)

Controls:
    draw            hold the left mouse button and move
    c  /  right-click   clear the canvas
    esc / close window  quit

It guesses continuously as you draw. A webpage-free demo using pygame for the
window and our own hand-written network for the guessing.

Note: digits on screen are drawn in a seven-segment (calculator) style with
plain rectangles, so the demo doesn't depend on pygame's font module (which is
broken on Python 3.14).
"""

import os
import numpy as np
from PIL import Image

import pygame

import data
from model import Network

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "models", "mnist_weights.npz")

CANVAS = 280          # drawing area is 280x280 pixels (10x the 28x28 MNIST grid)
PANEL = 220           # width of the results panel on the right
WINDOW_H = 430        # taller than the canvas so all ten bars fit on screen
BRUSH = 12            # brush radius in pixels
BG = (0, 0, 0)        # black background -- MNIST digits are light on dark
INK = (255, 255, 255) # white stroke

# Which of the 7 segments light up for each digit.
#   segments:  a=top  b=top-right  c=bottom-right  d=bottom
#              e=bottom-left  f=top-left  g=middle
SEGMENTS = {
    0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc",
    5: "afgcd", 6: "afgecd", 7: "abc", 8: "abcdefg", 9: "abcdfg",
}


def draw_digit(screen, digit, x, y, w, h, t, color):
    """Draw one digit in seven-segment style at (x, y), size w x h, stroke t."""
    half = (h - 3 * t) / 2
    seg_rects = {
        "a": (x + t, y, w - 2 * t, t),
        "f": (x, y + t, t, half),
        "b": (x + w - t, y + t, t, half),
        "g": (x + t, y + t + half, w - 2 * t, t),
        "e": (x, y + 2 * t + half, t, half),
        "c": (x + w - t, y + 2 * t + half, t, half),
        "d": (x + t, y + 2 * (t + half), w - 2 * t, t),
    }
    for seg in SEGMENTS[digit]:
        pygame.draw.rect(screen, color, seg_rects[seg])


def to_mnist_vector(gray):
    """Turn a drawing (2D array, white strokes on black) into a 784-vector
    that looks like MNIST: cropped to the digit, scaled to fit ~20x20, then
    centered inside a 28x28 box. Returns None if the canvas is blank.

    This matches how the real MNIST images were made, so the network sees
    something familiar.
    """
    ys, xs = np.where(gray > 0)        # pixels that have ink
    if len(xs) == 0:
        return None                    # nothing drawn yet

    # Crop tightly to the drawn digit.
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = gray[y0:y1 + 1, x0:x1 + 1]

    # Scale the longest side to 20px, keeping the shape's proportions.
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)
    small = np.asarray(small, dtype=np.float32)

    # Paste it roughly centered into a 28x28 black box...
    canvas = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = small

    # ...then shift so the CENTER OF MASS sits at the middle (14, 14). This is
    # exactly how the real MNIST images were centered. It matters a lot for
    # lopsided digits like 7 (ink is top-heavy), whose center of mass is far
    # from the box center -- without this the network sees it off-position.
    total = canvas.sum()
    if total > 0:
        rows = np.arange(28)
        cy = (rows[:, None] * canvas).sum() / total   # mass-weighted row
        cx = (rows[None, :] * canvas).sum() / total   # mass-weighted column
        shift_y = int(round(14 - cy))
        shift_x = int(round(14 - cx))
        canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))

    return (canvas / 255.0).reshape(1, 784)   # same 0..1 scaling as training


def render(screen, canvas, probs):
    """Draw one full frame: the canvas, the big guess, and the ten bars."""
    screen.fill((30, 30, 30))
    screen.blit(canvas, (0, 0))

    guess = int(probs.argmax()) if probs.sum() > 0 else None
    if guess is not None:
        # Big guessed digit at the top of the panel.
        draw_digit(screen, guess, CANVAS + PANEL // 2 - 35, 25, 70, 110, 12, (255, 255, 255))
        # Confidence shown as a wide bar under it.
        pygame.draw.rect(screen, (90, 90, 90), (CANVAS + 35, 160, 150, 14), 1)
        pygame.draw.rect(screen, (120, 200, 120), (CANVAS + 35, 160, int(probs[guess] * 150), 14))

    # A small labelled bar for every digit 0-9.
    for d in range(10):
        y = 205 + d * 21
        draw_digit(screen, d, CANVAS + 16, y - 1, 11, 15, 2, (200, 200, 200))  # tiny label
        pygame.draw.rect(screen, (90, 90, 90), (CANVAS + 42, y, 150, 13), 1)
        pygame.draw.rect(screen, (120, 200, 120), (CANVAS + 42, y, int(probs[d] * 150), 13))


def main():
    if not os.path.exists(WEIGHTS_PATH):
        print("No trained weights found at models/mnist_weights.npz")
        print("Train first:   python train.py")
        return

    net = Network().load(WEIGHTS_PATH)

    pygame.init()
    screen = pygame.display.set_mode((CANVAS + PANEL, WINDOW_H))
    pygame.display.set_caption("MNIST live demo -- draw a digit (c = clear)")
    clock = pygame.time.Clock()

    # The canvas we actually draw on (kept separate from the results panel).
    canvas = pygame.Surface((CANVAS, CANVAS))
    canvas.fill(BG)

    probs = np.zeros(10)
    drawing = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_c:
                    canvas.fill(BG)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    drawing = True
                elif event.button == 3:          # right-click clears
                    canvas.fill(BG)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drawing = False

        # Paint under the cursor while the button is held.
        if drawing:
            mx, my = pygame.mouse.get_pos()
            if mx < CANVAS:                       # only inside the canvas
                pygame.draw.circle(canvas, INK, (mx, my), BRUSH)

        # Read the canvas pixels and ask the network for a guess.
        # surfarray gives (width, height, 3); take one channel and transpose
        # to (height, width) so rows are y and columns are x.
        rgb = pygame.surfarray.array3d(canvas)
        gray = rgb[:, :, 0].T.astype(np.float32)
        vec = to_mnist_vector(gray)
        if vec is not None:
            probs, _ = net.forward(vec)
            probs = probs[0]
        else:
            probs = np.zeros(10)

        render(screen, canvas, probs)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
