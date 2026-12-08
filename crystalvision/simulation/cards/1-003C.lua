-- Red Mage: 《Fire》《1》《Dull》: Choose 1 Forward. It cannot block this turn.
return {
    activated = {
        cp_cost = { "Fire", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:grant_keyword("Cannot Block") end
        end,
    },
}
