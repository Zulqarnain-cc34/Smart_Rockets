"""Make the demo video and GIF: one real run, a few generations shown flying,
with the learning curve growing beside them.

    python tools/make_demo.py               # seed 0, 150 generations
    python tools/make_demo.py 3 200         # seed 3, 200 generations

Writes media/demo_smart_rockets.mp4 (1920x1080) and media/demo.gif (960x540).
Needs ffmpeg and Pillow (pip install pillow).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smart_rockets import Population, make_config                                    # noqa: E402
from smart_rockets.config import (CRASHED, FLYING, HEIGHT, HIT, N_FRAMES, ROCKET_SIZE,  # noqa: E402
                                  TARGET, TARGET_RADIUS, WIDTH)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
GENERATIONS = int(sys.argv[2]) if len(sys.argv) > 2 else 150

# Frames are drawn SS times larger, then scaled down: smooth lines without antialiasing support.
SS = 2
W, H, FPS = 1920, 1080, 30
SECONDS_PER_GENERATION = 2.6
HOLD_SECONDS = 0.8                         # pause on the final picture of each generation

SCALE = 1.08                               # world 1200 x 800 -> 1296 x 864 px
WORLD_X, WORLD_Y = 48, 150
WORLD_W, WORLD_H = WIDTH * SCALE, HEIGHT * SCALE
SIDE_X = WORLD_X + WORLD_W + 56

BACKGROUND, SKY = (14, 16, 23), (7, 9, 14)
WHITE, GREY, DIM, FRAME = (238, 240, 244), (150, 156, 168), (88, 94, 106), (40, 44, 56)
BLUE, GREEN, RED, ORANGE = (110, 150, 240), (72, 214, 124), (232, 76, 76), (244, 160, 60)
OBSTACLE = (128, 130, 146)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for folder in ("/usr/share/fonts/TTF", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
        if (Path(folder) / name).exists():
            return ImageFont.truetype(str(Path(folder) / name), size * SS)
    return ImageFont.load_default()


F_TITLE, F_HUGE, F_BIG, F_MID, F_SMALL = font(64, True), font(40, True), font(30, True), font(24), font(19)


def s(*values):
    """Layout coordinates (1920 x 1080) -> drawing coordinates."""
    return [v * SS for v in values]


def to_screen(x, y):
    """World position (y up) -> drawing coordinates."""
    return (WORLD_X + x * SCALE) * SS, (WORLD_Y + (HEIGHT - y) * SCALE) * SS


def dim(colour, k=0.6):
    return tuple(int(c * k) for c in colour)


# ----------------------------------------------------------------------------- the run
def evolve():
    population = Population(make_config(), SEED)
    flights, stats = [], []
    for g in range(GENERATIONS):
        result, st = population.step(record=True)
        flights.append(result)
        stats.append(st)
        print(f"\rgeneration {g + 1}/{GENERATIONS}  hits {st['hits']}", end="", flush=True)
    print()
    return population.cfg, flights, stats


def pick_generations(stats):
    """Generations to show, each with a caption."""
    hits = [st["hits"] for st in stats]
    first_hit = next((g for g, h in enumerate(hits) if h), None)
    picks = {0: "Random flight plans: every rocket fires its thrusters at random",
             8: "Rockets that got closer became parents"}
    if first_hit is not None:
        picks[first_hit] = "The first rocket finds a way around the wall"
        middle = min(first_hit + max(10, (GENERATIONS - first_hit) // 3), GENERATIONS - 1)
        picks[middle] = "Its route spreads through the population"
        best = int(np.argmax(hits))
        if best not in picks and best > middle:
            picks[best] = "Most of the population has learned the route"
        else:
            picks[GENERATIONS - 1] = "Most of the population has learned the route"
    return dict(sorted(picks.items())), first_hit


# ----------------------------------------------------------------------------- drawing
def draw_world(im, dr, cfg, result, t, sprite):
    dr.rectangle([*to_screen(0, HEIGHT), *to_screen(WIDTH, 0)], fill=SKY)
    for ox, oy, ow, oh in cfg.obstacles:
        dr.rounded_rectangle([*to_screen(ox, oy + oh), *to_screen(ox + ow, oy)], radius=4 * SS, fill=OBSTACLE)
    tx, ty = to_screen(*TARGET)
    r = TARGET_RADIUS * SCALE * SS
    dr.ellipse([tx - r * 1.6, ty - r * 1.6, tx + r * 1.6, ty + r * 1.6], outline=dim(RED, 0.35), width=2 * SS)
    dr.ellipse([tx - r, ty - r, tx + r, ty + r], outline=RED, width=3 * SS)
    dr.ellipse([tx - 6 * SS, ty - 6 * SS, tx + 6 * SS, ty + 6 * SS], fill=RED)

    for i in range(result.n):
        end = min(t, result.end_frame[i])
        stopped = t >= result.end_frame[i] and result.status[i] != FLYING
        colour = (GREEN if result.status[i] == HIT else RED) if stopped else BLUE
        points = [to_screen(x, y) for x, y in result.path[i, : end + 1: 6]] + [to_screen(*result.path[i, end])]
        if len(points) > 1:
            dr.line(points, fill=dim(colour, 0.75 if stopped and result.status[i] == HIT else 0.5),
                    width=2 * SS, joint="curve")
    for i in range(result.n):
        f = min(t, result.end_frame[i])
        x, y = to_screen(*result.path[i, f])
        image = sprite.rotate(np.degrees(result.angles[i, f]), expand=True, resample=Image.BICUBIC)
        im.paste(image, (int(x - image.width / 2), int(y - image.height / 2)), image)


def draw_header(dr, caption):
    dr.text(s(WORLD_X, 40), "SMART ROCKETS", font=F_HUGE, fill=WHITE)
    dr.text(s(WORLD_X, 96), caption, font=F_MID, fill=ORANGE)


def draw_side(dr, cfg, stats, g, first_hit, t, result):
    x0 = SIDE_X
    dr.text(s(x0, WORLD_Y), f"Generation {g + 1}", font=F_BIG, fill=WHITE)
    dr.text(s(x0, WORLD_Y + 44), f"frame {t:4d} / {N_FRAMES}", font=F_SMALL, fill=GREY)
    hits_now = int(((result.status == HIT) & (result.end_frame <= t)).sum())
    crashed_now = int(((result.status == CRASHED) & (result.end_frame <= t)).sum())
    rows = [("rockets", f"{result.n}", WHITE), ("reached target", f"{hits_now}", GREEN),
            ("crashed", f"{crashed_now}", RED), ("closest", f"{stats[g]['closest']:.0f} px", WHITE)]
    for j, (label, value, colour) in enumerate(rows):
        y = WORLD_Y + 96 + j * 40
        dr.text(s(x0, y), label, font=F_MID, fill=GREY)
        dr.text(s(x0 + 300, y), value, font=F_MID, fill=colour)

    # learning curve: hits per generation so far
    cx, cy, cw, ch = x0, WORLD_Y + 330, W - x0 - 48, 260
    dr.text(s(cx, cy - 36), "Hits per generation", font=F_MID, fill=WHITE)
    dr.rectangle(s(cx, cy, cx + cw, cy + ch), outline=FRAME, width=2 * SS)
    top = max(max(st["hits"] for st in stats), 1)
    bar = cw / len(stats)
    for j in range(g + 1):
        h = stats[j]["hits"] / top * (ch - 8)
        if h > 0:
            dr.rectangle(s(cx + j * bar, cy + ch - 2 - h, cx + (j + 1) * bar, cy + ch - 2),
                         fill=GREEN if j == g else dim(GREEN, 0.6))
    dr.line(s(cx + (g + 1) * bar, cy + 2, cx + (g + 1) * bar, cy + ch - 2), fill=DIM, width=SS)
    dr.text(s(cx, cy + ch + 10), "1", font=F_SMALL, fill=DIM)
    end_label = str(len(stats))
    dr.text((s(cx + cw)[0] - dr.textlength(end_label, font=F_SMALL), s(cy + ch + 10)[0]), end_label,
            font=F_SMALL, fill=DIM)
    dr.text((s(cx + cw / 2)[0] - dr.textlength("generation", font=F_SMALL) / 2, s(cy + ch + 10)[0]),
            "generation", font=F_SMALL, fill=DIM)

    if first_hit is not None:
        msg = "no rocket has reached the target yet" if g < first_hit else f"first hit: generation {first_hit + 1}"
        dr.text(s(x0, cy + ch + 60), msg, font=F_MID, fill=ORANGE if g >= first_hit else GREY)
    dr.text(s(x0, cy + ch + 120),
            f"{cfg.population_size} rockets per generation. Each one\n"
            "replays its own flight plan: the thrust\n"
            "of 4 thrusters on every frame. The best\n"
            "plans are crossed and mutated.",
            font=F_SMALL, fill=GREY, spacing=8 * SS)


def card(lines):
    im = Image.new("RGB", (W * SS, H * SS), BACKGROUND)
    dr = ImageDraw.Draw(im)
    total = sum(f.size + 28 * SS for _, f, _ in lines)
    y = (H * SS - total) / 2
    for text, f, colour in lines:
        dr.text(((W * SS - dr.textlength(text, font=f)) / 2, y), text, font=f, fill=colour)
        y += f.size + 28 * SS
    return im


# ----------------------------------------------------------------------------- output
def main():
    cfg, flights, stats = evolve()
    picks, first_hit = pick_generations(stats)
    print("showing generations", [g + 1 for g in picks])
    size = int(ROCKET_SIZE * SCALE * SS * 1.15)
    sprite = Image.open(ROOT / "assets" / "rocket.png").convert("RGBA").resize((size, size), Image.LANCZOS)

    mp4 = ROOT / "media" / "demo_smart_rockets.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)

    def write(im, seconds=None):
        frame = im.resize((W, H), Image.LANCZOS).tobytes()
        for _ in range(int(seconds * FPS) if seconds else 1):
            ffmpeg.stdin.write(frame)

    write(card([("SMART ROCKETS", F_TITLE, WHITE),
                ("Rockets learn to fly around a wall to the target", F_BIG, GREY),
                ("genetic algorithm  ·  2D physics: gravity, drag, an obstacle", F_MID, DIM)]), 2.5)
    for g, caption in picks.items():
        result = flights[g]
        last = int(result.end_frame.max())               # stop when the last rocket has stopped
        frames = np.linspace(0, last, int(SECONDS_PER_GENERATION * FPS)).astype(int)
        for k, t in enumerate(list(frames) + [last] * int(HOLD_SECONDS * FPS)):
            if k > len(frames):                         # holding the last picture: reuse it
                write(im)
                continue
            im = Image.new("RGB", (W * SS, H * SS), BACKGROUND)
            dr = ImageDraw.Draw(im)
            draw_header(dr, caption)
            draw_world(im, dr, cfg, result, t, sprite)
            draw_side(dr, cfg, stats, g, first_hit, t, result)
            write(im)
        print(f"  generation {g + 1} done")
    best = max(stats, key=lambda st: st["hits"])
    fastest = min(st["fastest_hit_frame"] for st in stats if st["fastest_hit_frame"] is not None)
    write(card([(f"After {GENERATIONS} generations", F_TITLE, WHITE),
                (f"up to {best['hits']} of {cfg.population_size} rockets reach the target", F_BIG, GREEN),
                (f"fastest flight: {fastest} frames of {N_FRAMES}", F_MID, GREY),
                ("Python  ·  NumPy  ·  Numba  ·  pygame", F_MID, DIM)]), 3)
    ffmpeg.stdin.close()
    ffmpeg.wait()

    gif = ROOT / "media" / "demo.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf",
                    "fps=15,scale=960:-1:flags=lanczos,split[a][b];"
                    "[a]palettegen=max_colors=256:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle", str(gif)], check=True)
    print("wrote", mp4, "and", gif)


if __name__ == "__main__":
    main()
