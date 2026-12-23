-- Cinque (3-014C): 《火》《ダル》: Choose 1 Forward. If possible, it must
-- block this turn.
-- Homerun Swing 《S》: Cinque gains +5000 power and Brave until the end of
-- the turn. You can only use this ability during your turn.
return {
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:grant_keyword("Must Block") end
        end,
    },
    activated2 = {
        special_discard = true,
        turn_only = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:gain_power(5000)
            source:grant_keyword("Brave")
        end,
    },
}
