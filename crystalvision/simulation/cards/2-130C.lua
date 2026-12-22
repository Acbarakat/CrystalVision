-- Astrologian (Backup): 《Water》《Water》《Dull》: Choose 1 Forward. Activate it.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Water", "Water" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:activate() end
        end,
    },
}
