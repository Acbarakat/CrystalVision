-- Ninja (Backup): 《Lightning》《Lightning》《Dull》: Choose 1 Forward. Deal it
-- 2000 damage.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Lightning", "Lightning" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(2000) end
        end,
    },
}
