-- Agrias (16-023H): If you control a [Category (FFT)] Character other than
-- Agrias, Agrias gains +3000 power.
-- When Agrias is chosen by your opponent's Summons or abilities, your opponent
-- discards 1 card from their hand.
-- When Agrias attacks, gain 《C》.
-- BLOCKED (not scripted): "When Agrias attacks, gain 《C》." (Crystals are not
-- modelled)
return {
    power_grants = {
        {
            amount = 3000, scale = "self",
            condition = { scope = "mine", category = "FFT", exclude_self = true, min = 1 },
        },
    },
    on_chosen_by_opponent = function(ctx) ctx:discard_from_hand("opponent", 1) end,
}
