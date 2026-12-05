import pandas as pd


class FFTCGDealer:
    """Initialize a uno dealer class"""

    def __init__(self, np_random, deck: pd.DataFrame):
        self.np_random = np_random
        self.deck: pd.DataFrame = deck.copy(deep=True)
        self.shuffle()

    @property
    def name(self) -> str:
        return self.deck.attrs["name"]

    def shuffle(self):
        """Shuffle the deck"""
        self.deck = self.deck.sample(
            frac=1, random_state=self.np_random, ignore_index=True
        )
        self.deck.drop(columns=["index"], inplace=True, errors="ignore")

    def draw_cards(self, player, num):
        """Deal some cards from deck to one player

        Args:
            player (object): The object of DoudizhuPlayer
            num (int): The number of cards to be dealed
        """
        player.add_to_hand(self.deck.iloc[:num])
        self.deck = self.deck.iloc[num:].reset_index(drop=True)

    def take_damage(self, player, damage):
        """Take damage from one player

        Args:
            player (object): The object of DoudizhuPlayer
            damage (int): The amount of damage to be taken
        """
        for _ in range(damage):
            player.add_to_damage_zone(self.deck.iloc[0])
            self.deck = self.deck.iloc[1:].reset_index(drop=True)
