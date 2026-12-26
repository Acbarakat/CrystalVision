-- Dragoon (4-119C): 《雷》: Dragoon gains +2000 power until the end of the turn.
-- You can only use this ability once per turn.
return {
    activated = {
        cp_cost = { "Lightning" },
        once_per_turn = true,
        on_resolve = function(ctx) ctx:source():gain_power(2000) end,
    },
}
