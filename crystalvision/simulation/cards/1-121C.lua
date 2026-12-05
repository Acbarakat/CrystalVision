-- Red Mage: 《Lightning》《Dull》: choose 1 Forward; it gains Haste until
-- the end of the turn.
return {
    activated = {
        cp_cost = { "Lightning" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:grant_keyword("Haste") end
        end,
    },
}
