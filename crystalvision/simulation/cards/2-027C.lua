-- Scholar (Backup): 《Ice》《Dull》: Choose 1 dull Forward. Deal it 2000 damage.
local DULL_FORWARD = { kind = "Forward", dull = true }
return {
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(DULL_FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(DULL_FORWARD)
            if target then target:deal_damage(2000) end
        end,
    },
}
