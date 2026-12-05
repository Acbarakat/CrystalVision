from argparse import Action, ArgumentParser

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.env import fftcg_1v1


class LoadDeckAction(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        decks = list(map(load_deck, values))
        namespace.decks = decks
        return decks


if __name__ == "__main__":
    from time import sleep

    parser = ArgumentParser("Simulate FFTCG Game")
    parser.add_argument("decks", nargs="+", action=LoadDeckAction)
    parser.add_argument(
        "--seed", default=42, type=int, help="Set the seed for reproducibility"
    )
    parser.add_argument(
        "--showdown", action="store_true", help="Enable showdown mode for testing"
    )

    args = parser.parse_args()

    if len(args.decks) < 2:
        parser.error("The 'decks' argument requires at least two values.")

    env = fftcg_1v1.env(
        decks=args.decks, render_mode="human", showdown_mode=args.showdown
    )
    env.reset(seed=args.seed)

    print(env)

    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()

        if termination or truncation:
            action = None
        else:
            # Here you would implement your policy to select an action
            # For this example, we use a random action
            action = env.action_space(agent).sample()

        env.step(action)
    sleep(60)
    env.close()
