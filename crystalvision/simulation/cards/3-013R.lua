-- Amarant (3-013R): 《ダル》, put 1 Forward into the Break Zone: Choose 1
-- Forward. Deal it damage equal to the power of the Forward put in the Break
-- Zone.
return {
    activated = {
        dull_source = true,
        sacrifice_forward = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            -- Last-known power of the Forward paid as the cost (CR 6.4.2).
            if target then target:deal_damage(ctx:sacrificed_power()) end
        end,
    },
}
