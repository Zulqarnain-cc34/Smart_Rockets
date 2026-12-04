"""pygame window: each generation is simulated first (fast), then replayed on screen.

Keys: F fast mode (no animation)   + / - speed   SPACE pause   S save   ESC / Q / close: save and quit
"""
import math
import sys
from pathlib import Path

from . import checkpoint
from .config import CRASHED, FLYING, HEIGHT, HIT, N_FRAMES, ROCKET_SIZE, TARGET_RADIUS, WIDTH
from .physics import target_at

ASSETS = Path(__file__).resolve().parent.parent / "assets"

BACKGROUND = (12, 14, 20)
OBSTACLE_COLOUR = (120, 120, 130)
TARGET_COLOUR = (220, 50, 50)
TEXT_COLOUR = (230, 230, 230)
TRAIL_COLOURS = {HIT: (60, 200, 110), CRASHED: (150, 60, 60), FLYING: (90, 110, 160)}
MAX_SPEED = 80                 # frames per screen update at the fastest replay


def screen_y(y):
    """Physics y (up) -> pygame y (down)."""
    return HEIGHT - y


class Viewer:
    def __init__(self, population, checkpoint_path, fps=60):
        import pygame                                   # only this module needs pygame
        self.pg = pygame
        self.population, self.checkpoint_path, self.fps = population, checkpoint_path, fps
        pygame.init()
        self.win = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Smart Rockets")
        self.font = pygame.font.SysFont(None, 24)
        self.clock = pygame.time.Clock()
        image = pygame.image.load(str(ASSETS / "rocket.png")).convert_alpha()
        self.sprite = pygame.transform.scale(image, (ROCKET_SIZE, ROCKET_SIZE))   # loaded once
        self.fast = False              # fast mode: no animation, only the final trails
        self.paused = False
        self.speed = 6                 # frames per screen update

    # ---------------------------------------------------------------- main loop
    def run(self, on_generation=None):
        while True:
            result, stats = self.population.step(record=True)
            if on_generation:
                on_generation(result, stats)
            if self.fast:
                self.handle_events()
                self.draw(result, stats, N_FRAMES - 1, trails=True)
            else:
                self.replay(result, stats)

    def replay(self, result, stats):
        """Animate the flown generation frame by frame (stops early if fast mode is switched on)."""
        frame = 0
        while frame < N_FRAMES and not self.fast:
            self.handle_events()
            if not self.paused:
                frame += self.speed
            self.draw(result, stats, min(frame, N_FRAMES - 1), trails=False)
            self.clock.tick(self.fps)

    def save(self):
        checkpoint.save(self.population, self.checkpoint_path)
        print(f"saved {self.checkpoint_path}")

    def quit(self):
        self.save()
        self.pg.quit()
        sys.exit()

    def handle_events(self):
        pg = self.pg
        for event in pg.event.get():
            if event.type == pg.QUIT:                   # the window's close button
                self.quit()
            if event.type != pg.KEYDOWN:
                continue
            if event.key in (pg.K_ESCAPE, pg.K_q):
                self.quit()
            elif event.key == pg.K_f:
                self.fast = not self.fast
            elif event.key == pg.K_SPACE:
                self.paused = not self.paused
            elif event.key == pg.K_s:
                self.save()
            elif event.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                self.speed = min(MAX_SPEED, self.speed * 2)
            elif event.key in (pg.K_MINUS, pg.K_KP_MINUS):
                self.speed = max(1, self.speed // 2)

    # ---------------------------------------------------------------- drawing
    def draw(self, result, stats, frame, trails):
        pg, win, cfg = self.pg, self.win, self.population.cfg
        win.fill(BACKGROUND)
        for ox, oy, ow, oh in cfg.obstacles:
            pg.draw.rect(win, OBSTACLE_COLOUR, (ox, screen_y(oy + oh), ow, oh))
        tx, ty = target_at(cfg, frame)
        pg.draw.circle(win, TARGET_COLOUR, (tx, screen_y(ty)), TARGET_RADIUS, 2)
        if trails:
            self.draw_trails(result)
        self.draw_rockets(result, frame)
        self.draw_status_line(result, stats, frame)
        pg.display.update()

    def draw_trails(self, result):
        """Each rocket's whole path (every 10th frame), coloured by how it ended."""
        for i in range(result.n):
            points = [(x, screen_y(y)) for x, y in result.path[i, : result.end_frame[i] + 1: 10]]
            if len(points) > 1:
                self.pg.draw.lines(self.win, TRAIL_COLOURS[int(result.status[i])], False, points, 1)

    def draw_rockets(self, result, frame):
        for i in range(result.n):
            f = frame if result.status[i] == FLYING else min(frame, result.end_frame[i])   # stopped rockets stay put
            image = self.pg.transform.rotate(self.sprite, math.degrees(result.angles[i, f]))
            centre = (result.path[i, f, 0], screen_y(result.path[i, f, 1]))
            self.win.blit(image, image.get_rect(center=centre))

    def draw_status_line(self, result, stats, frame):
        fastest = "-" if stats["fastest_hit_frame"] is None else stats["fastest_hit_frame"]
        text = (f"gen {stats['generation']}   frame {frame}/{N_FRAMES}   hits {stats['hits']}/{result.n}   "
                f"crashed {stats['crashed']}   fastest hit {fastest}   world {self.population.cfg.world}   "
                f"[F]ast {'ON' if self.fast else 'off'}  [+/-] speed {self.speed}  [S]ave  [ESC] quit")
        self.win.blit(self.font.render(text, True, TEXT_COLOUR), (10, 8))
