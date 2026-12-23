-- Blue Mage (3-121C): 《水》《水》《1》《ダル》, put Blue Mage into the Break
-- Zone: Choose 1 Forward of cost 5 or higher. Return it to its owner's hand.
return {
    activated = {
        cp_cost = { "Water", "Water", "any" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", min_cost = 5 })
            if target then target:return_to_hand() end
        end,
    },
}
