-- Black Mage (3-107C): 《雷》《雷》《2》《ダル》, put Black Mage into the Break
-- Zone: Choose 1 active Forward of cost 3 or less. Break it.
return {
    activated = {
        cp_cost = { "Lightning", "Lightning", "any", "any" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", dull = false, max_cost = 3 })
            if target then target:destroy() end
        end,
    },
}
