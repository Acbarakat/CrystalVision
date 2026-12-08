-- Ninja (III): 《Wind》, discard 1 card from your hand: Choose 1 Forward.
-- Deal it 2000 damage.
return {
    activated = {
        cp_cost = { "Wind" },
        discard_cost = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(2000) end
        end,
    },
}
