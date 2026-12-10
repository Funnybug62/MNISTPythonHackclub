"""
Controls:
    draw                hold the left mouse button and move 
    c  /  right-click   clear the canvas
    esc / close window  quit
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
    """
    turn the drawing into a vector that the network can read
    """
    ys, xs = np.where(gray > 0)       
    if len(xs) == 0:
        return None

    # crop the digit
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = gray[y0:y1 + 1, x0:x1 + 1]

    # scale longest side to ~20px while maintaining the proportion
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)
    small = np.asarray(small, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = small

    # center the digit
    total = canvas.sum()
    if total > 0:
        rows = np.arange(28)
        cy = (rows[:, None] * canvas).sum() / total
        cx = (rows[None, :] * canvas).sum() / total
        shift_y = int(round(14 - cy))
        shift_x = int(round(14 - cx))
        canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))

    return (canvas / 255.0).reshape(1, 784)


def content_origin(screen):
    w, h = screen.get_size()
    ox = max(0, (w - (CANVAS + PANEL)) // 2)
    oy = max(0, (h - WINDOW_H) // 2)
    return ox, oy


def render(screen, canvas, probs):
    screen.fill((30, 30, 30))
    ox, oy = content_origin(screen)
    screen.blit(canvas, (ox, oy))
    pygame.draw.rect(screen, (255, 255, 255), (ox - 3, oy - 3, CANVAS + 6, CANVAS + 6), 3)

    # big guess
    guess = int(probs.argmax()) if probs.sum() > 0 else None
    if guess is not None:
        draw_digit(screen, guess, ox + CANVAS + PANEL // 2 - 35, oy + 25, 70, 110, 12, (255, 255, 255))
        pygame.draw.rect(screen, (90, 90, 90), (ox + CANVAS + 35, oy + 160, 150, 14), 1)
        pygame.draw.rect(screen, (120, 200, 120), (ox + CANVAS + 35, oy + 160, int(probs[guess] * 150), 14))

    #sub bars
    for d in range(10):
        y = oy + 205 + d * 21
        draw_digit(screen, d, ox + CANVAS + 16, y - 1, 11, 15, 2, (200, 200, 200))  # tiny label
        pygame.draw.rect(screen, (90, 90, 90), (ox + CANVAS + 42, y, 150, 13), 1)
        pygame.draw.rect(screen, (120, 200, 120), (ox + CANVAS + 42, y, int(probs[d] * 150), 13))


def main():
    if not os.path.exists(WEIGHTS_PATH):
        print("no trained weights found")
        return

    net = Network().load(WEIGHTS_PATH)

    pygame.init()
    # RESIZABLE lets you drag the window bigger. The canvas and panel stay a
    # fixed size but stay centered; the extra space just shows background.
    screen = pygame.display.set_mode((CANVAS + PANEL, WINDOW_H), pygame.RESIZABLE)
    pygame.display.set_caption("testestestest")
    clock = pygame.time.Clock()

    canvas = pygame.Surface((CANVAS, CANVAS))
    canvas.fill(BG)

    probs = np.zeros(10)
    drawing = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                # grow the window, but never smaller than the content needs
                w = max(event.w, CANVAS + PANEL)
                h = max(event.h, WINDOW_H)
                screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_c:
                    canvas.fill(BG)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    drawing = True
                elif event.button == 3:  # right click to clear
                    canvas.fill(BG)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drawing = False

        if drawing:
            mx, my = pygame.mouse.get_pos()
            ox, oy = content_origin(screen)
            cx, cy = mx - ox, my - oy             # mouse -> canvas coordinates
            if 0 <= cx < CANVAS and 0 <= cy < CANVAS:   # only inside the canvas
                pygame.draw.circle(canvas, INK, (cx, cy), BRUSH)

        # read the pixels and transpose the array from (w, h, 3) to (h, w)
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
