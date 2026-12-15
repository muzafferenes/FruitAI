
import pygame
from game import FruitGame, GameRenderer


def main():
    game = FruitGame()
    renderer = GameRenderer()
    clock = pygame.time.Clock()

    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                if event.key == pygame.K_r:
                    game.reset()

        if not running:
            break

        keys = pygame.key.get_pressed()

        action = 0

        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            action = 1

        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            action = 2

        if not game.done:
            game.step(action)

        renderer.draw(game)
        clock.tick(60)

    renderer.close()


if __name__ == "__main__":
    main()
