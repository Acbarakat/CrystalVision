-- Firion (DFF): 《1》: First Strike until end of turn. 《1》: Brave until end of
-- turn. 《2》: Choose 1 Forward. Deal it 1000 damage. 《2》: +1000 power until
-- end of turn.
return {
    activated = {
        cp_cost = { "any" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("First Strike")
        end,
    },
    activated2 = {
        cp_cost = { "any" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("Brave")
        end,
    },
    activated3 = {
        cp_cost = { "any", "any" },
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(1000) end
        end,
    },
    activated4 = {
        cp_cost = { "any", "any" },
        on_resolve = function(ctx)
            ctx:source():gain_power(1000)
        end,
    },
}
