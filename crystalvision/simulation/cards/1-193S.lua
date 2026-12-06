-- Jihl Nabaat: EX Burst freezes up to two Forwards; Special Ability dulls and
-- Freezes one Forward after paying S, Ice CP, and dulling Jihl.
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_forwards(2)) do
            target:freeze()
        end
    end,
    on_ex_burst = function(ctx)
        for _, target in ipairs(ctx:choose_forwards(2)) do
            target:freeze()
        end
    end,
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then
                target:dull()
                target:freeze()
            end
        end,
    },
}
