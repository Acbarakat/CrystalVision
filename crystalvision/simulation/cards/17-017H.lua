-- Sabin (17-017H): The cost required to cast Sabin is reduced by 1 for each
-- [Category (VI)] Character you control (it cannot become 0).
-- Chakra 《S》: Activate all the Forwards other than Sabin you control. They
-- gain +2000 power until the end of the turn.
-- Aura Cannon 《S》: Choose 1 Forward. Deal it 8000 damage.
-- BLOCKED (not scripted): "The cost required to cast Sabin is reduced by 1 for
-- each [Category (VI)] Character you control" (cost_reduction_per_category
-- counts Forwards only)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", exclude_self = true })) do
                forward:activate()
                forward:gain_power(2000)
            end
        end,
    },
    activated2 = {
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(8000) end
        end,
    },
}
