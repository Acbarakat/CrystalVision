-- Ranger: 《Fire》《1》《Dull》: Choose 1 Forward of cost 3 or less.
-- Deal it 2000 damage.
return {
    activated = {
        cp_cost = { "Fire", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward_filtered("all", 3)
            if target then target:deal_damage(2000) end
        end,
    },
}
