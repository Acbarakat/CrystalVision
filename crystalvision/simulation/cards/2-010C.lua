-- Warrior: 《Fire》: Warrior gains +1000 power until the end of the turn.
return {
    activated = {
        cp_cost = { "Fire" },
        on_resolve = function(ctx)
            ctx:source():gain_power(1000)
        end,
    },
}
