-- Physalis (18-030H): If you have 1 card or less in your hand, Physalis gains
-- +3000 power.
-- Discard 1 card: Remove the top 2 cards of your deck from the game. You can
-- cast them at any time you could normally cast them this turn. You can only
-- use this ability during your turn and only once per turn.
-- BLOCKED (not scripted): "Discard 1 card: Remove the top 2 cards of your deck
-- from the game. You can cast them ..." (needs casting from the removed zone)
return {
    power_grants = {
        { amount = 3000, scale = "self", condition = { zone = "hand", scope = "mine", max = 1 } },
    },
}
