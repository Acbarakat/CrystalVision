-- Black Mage: 《Fire》《Dull》, put Black Mage into the Break Zone:
-- Choose 1 Forward. Deal it 4000 damage.
return {
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:deal_damage(4000) end
        end,
    },
}
