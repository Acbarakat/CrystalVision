-- Gilgamesh (3-103H): 《火》: Choose 1 Forward. Deal it 2000 damage.
-- 《風》: Gilgamesh cannot be chosen by Summons during this turn.
-- 《土》: Gilgamesh gains +1000 power until the end of the turn.
-- 《雷》: Gilgamesh gains Haste until the end of the turn.
return {
    activated = {
        cp_cost = { "Fire" },
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(2000) end
        end,
    },
    activated2 = {
        cp_cost = { "Wind" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("Cannot Be Chosen By Summons")
        end,
    },
    activated3 = {
        cp_cost = { "Earth" },
        on_resolve = function(ctx)
            ctx:source():gain_power(1000)
        end,
    },
    activated4 = {
        cp_cost = { "Lightning" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("Haste")
        end,
    },
}
