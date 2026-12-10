import pandas as pd

from .dealer import FFTCGDealer as Dealer


class FFTCGPlayer:

    def __init__(self, player_id, np_random, deck):
        """Initilize a player.

        Args:
            player_id (int): The id of the player
        """
        self.np_random = np_random
        self.player_id = player_id
        self.dealer = Dealer(np_random, deck)
        self.hand = pd.DataFrame(columns=["code"])
        self.break_zone = pd.DataFrame(columns=["code"])
        self.damage_zone = pd.DataFrame(columns=["code"])
        self.rfg_zone = pd.DataFrame(columns=["code"])
        self.stack = []

    def add_to_hand(self, cards: pd.Series | pd.DataFrame):
        self.hand = pd.concat(
            [self.hand, cards], ignore_index=True
        )  # .drop("index", axis=1)
        self.hand.attrs["player"] = f"player_{self.player_id}"
        self.hand = self.hand.sort_values("code", ascending=True, ignore_index=True)

    def add_to_break_zone(self, card: pd.Series):
        self.break_zone = pd.concat(
            [self.break_zone, card.to_frame().T], ignore_index=True
        )  # .drop("index", axis=1)
        self.break_zone.attrs["player"] = f"player_{self.player_id}"
        self.break_zone = self.break_zone.sort_values(
            "code", ascending=True, ignore_index=True
        )

    def add_to_damage_zone(self, card: pd.Series):
        self.damage_zone = pd.concat(
            [self.damage_zone, card.to_frame().T], ignore_index=True
        )  # .drop("index", axis=1)
        self.damage_zone.attrs["player"] = f"player_{self.player_id}"
        self.damage_zone = self.damage_zone.sort_values(
            "code", ascending=True, ignore_index=True
        )

    def get_player_id(self):
        """Return the id of the player"""
        return self.player_id
