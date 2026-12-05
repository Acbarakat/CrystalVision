import os
from argparse import Action, ArgumentParser

import pandas as pd

from crystalvision.simulation.env import fftcg_1v1


class LoadDeckAction(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        decks = list(map(self.load_deck, values))
        namespace.decks = decks
        return decks

    def load_deck(self, deck_name) -> pd.DataFrame:
        file_path = os.path.join(
            os.path.dirname(__file__), "simulation", "decks", f"{deck_name}.csv"
        )

        df = pd.read_csv(file_path)
        if (card_count := df["amount"].sum()) != 50:
            raise ValueError(f"Expected 50 cards but {deck_name} has {card_count}")

        df = (
            df.reindex(df.index.repeat(df["amount"]))
            .drop("amount", axis=1)
            .reset_index()
        )
        df.attrs["name"] = deck_name

        # Check for valid cards
        return df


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
