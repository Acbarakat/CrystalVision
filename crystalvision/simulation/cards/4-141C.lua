-- Mime (4-141C): 《1》: Mime's power becomes the same as your opponent's weakest
-- Forward until the end of the turn.
return {
    activated = {
        cp_cost = { "any" },
        on_resolve = function(ctx)
            local weakest
            for _, forward in ipairs(ctx:forwards("opponent")) do
                local power = forward:power()
                if not weakest or power < weakest then weakest = power end
            end
            if weakest then ctx:source():set_power(weakest) end
        end,
    },
}
