-- Edward (Backup): 《Ice》《Ice》《Dull》: Choose 1 Forward. Dull it.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Ice", "Ice" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:dull() end
        end,
    },
}
