-- Iroha (8-004R): If a Fire Character you control deals damage to a Forward,
-- the damage increases by 1000 instead.
-- 《ダル》: Choose 1 Forward. Deal it 1000 damage.
-- BLOCKED (not scripted): "If a Fire Character you control deals damage to a
-- Forward, the damage increases by 1000 instead." (needs a dealer filter on
-- damage_modifiers rows)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(1000) end
        end,
    },
}
