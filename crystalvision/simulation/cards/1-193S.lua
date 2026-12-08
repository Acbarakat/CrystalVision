-- Jihl Nabaat: EX Burst freezes up to two Forwards; Special Ability dulls and
-- Freezes one Forward after paying S, Ice CP, and dulling Jihl.
local function freeze_up_to_two(ctx)
    for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })) do
        target:freeze()
    end
end
return {
    on_enter = freeze_up_to_two,
    on_ex_burst = freeze_up_to_two,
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
