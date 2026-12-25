import os
import random
import sys

import gymnasium as gym
import numpy as np
import pygame
from moviepy import ImageSequenceClip
from stable_baselines3 import PPO

mode = sys.argv[1] if len(sys.argv) > 1 else "base"
model = PPO.load(f"ppo_{mode}", device="cpu")
env = gym.make("LunarLander-v3", render_mode="rgb_array")

W, H, K = 1200, 800, 60  # video size, pixels per world unit
pygame.init()
screen = pygame.Surface((W, H))
font = pygame.font.Font(None, 40)
rng = random.Random(7)
stars = [(rng.randrange(W), rng.randrange(H), rng.choice((1, 1, 2, 3))) for _ in range(220)]


def px(p):
    return (p[0] * K, H - p[1] * K)


def shape(body):
    return [px(body.transform * v) for v in body.fixtures[0].shape.vertices]


def draw(action, score):
    u = env.unwrapped
    for y in range(H):  # night sky gradient
        t = y / H
        pygame.draw.line(screen, (int(5 + 35 * t), int(8 + 20 * t), int(25 + 60 * t)), (0, y), (W, y))
    for x, y, r in stars:
        pygame.draw.circle(screen, (220, 225, 255), (x, y), r)
    pygame.draw.circle(screen, (60, 120, 200), (1020, 130), 60)  # earth
    pygame.draw.circle(screen, (90, 170, 120), (1000, 115), 24)

    for poly in u.sky_polys:  # moon surface
        a, b = px(poly[0]), px(poly[1])
        pygame.draw.polygon(screen, (105, 105, 115), [a, b, (b[0], H), (a[0], H)])
        pygame.draw.line(screen, (190, 190, 200), a, b, 4)

    left, right = px((u.helipad_x1, u.helipad_y)), px((u.helipad_x2, u.helipad_y))
    pygame.draw.line(screen, (0, 230, 255), left, right, 8)
    for x, y in (left, right):
        pygame.draw.line(screen, (230, 230, 230), (x, y), (x, y - 60), 4)
        pygame.draw.polygon(screen, (255, 190, 0), [(x, y - 60), (x + 34, y - 50), (x, y - 40)])

    body = u.lander

    def local(x, y):
        return px(body.GetWorldPoint((x, y)))

    flick = rng.uniform(0.8, 1.2)
    if action == 2:  # main engine flame
        for w, length, color in ((0.28, 1.5, (255, 120, 0)), (0.15, 0.9, (255, 240, 150))):
            pygame.draw.polygon(screen, color, [local(-w, -0.3), local(w, -0.3), local(0, -0.3 - length * flick)])
    if action in (1, 3):  # side engine flame
        s = 2 - action
        pygame.draw.polygon(screen, (255, 160, 40),
                            [local(0.5 * s, 0.56), local(0.5 * s, 0.36), local((0.5 + 0.7 * flick) * s, 0.46)])

    for leg in u.legs:
        color = (80, 255, 140) if leg.ground_contact else (200, 200, 210)
        pygame.draw.polygon(screen, color, shape(leg))

    hull = shape(body)
    pygame.draw.polygon(screen, (225, 230, 240), hull)
    pygame.draw.polygon(screen, (90, 100, 130), hull, 4)
    pygame.draw.circle(screen, (40, 150, 230), local(0, 0.2), 13)  # window
    pygame.draw.circle(screen, (255, 255, 255), local(-0.06, 0.26), 4)

    screen.blit(font.render(f"Mode: {mode}    Score: {score:.0f}", True, (255, 255, 255)), (25, 25))
    return np.transpose(pygame.surfarray.array3d(screen), (1, 0, 2)).copy()


frames = []
for episode in range(3):
    obs, info = env.reset()
    score, done = 0.0, False
    while not done:
        action = int(model.predict(obs, deterministic=True)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward
        done = terminated or truncated
        frames.append(draw(action, score))
    frames += [frames[-1]] * 50  # pause for one second

env.close()
os.makedirs("videos_hd", exist_ok=True)
ImageSequenceClip(frames, fps=50).write_videofile(f"videos_hd/{mode}.mp4")