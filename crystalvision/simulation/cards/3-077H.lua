-- Galuf (3-077H): If you have 4 or more cards in your hand, Galuf gains
-- +2000 power.
-- If you have 5 or more cards in your hand, Galuf gains Brave.
return {
    power_grants = {
        { amount = 2000, scale = "self", condition = { zone = "hand", scope = "mine", min = 4 } },
    },
    conditional_keywords = {
        { keyword = "Brave", condition = { zone = "hand", scope = "mine", min = 5 } },
    },
}
