-- Wakka (X): attack grants a Forward +1000 per Forward you control;
-- Status Reels removes abilities and sets power to 1000.
return {
    on_attack = function(ctx)
        local target = ctx:choose_forward_filtered("mine")
        if target then target:gain_power(1000 * ctx:own_forward_count()) end
    end,
    activated = {
        cp_cost = { "Water" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then
                target:set_power(1000)
                target:suppress_abilities()
            end
        end,
    },
}
