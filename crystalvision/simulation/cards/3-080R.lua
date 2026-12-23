-- Black Tortoise l'Cie Gilgamesh (3-080R): Brave
-- 《ダル》: Choose 1 Forward. It loses First Strike until the end of the turn.
-- 《ダル》: Black Tortoise l'Cie Gilgamesh gains +2000 power until the end of
-- the turn.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:remove_keyword("First Strike") end
        end,
    },
    activated2 = {
        dull_source = true,
        on_resolve = function(ctx)
            ctx:source():gain_power(2000)
        end,
    },
}
