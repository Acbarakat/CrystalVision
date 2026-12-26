-- Glaciela Wezette (17-113L): You can pay with 《C》 instead of 《S》 when paying
-- for the special abilities of [Category (FFBE)] Characters you control.
-- When Glaciela Wezette enters the field, gain 《C》.
-- Surefire Burst 《S》《水》《1》: Choose 1 Forward. Deal it 2000 damage for each
-- Character you control.
-- BLOCKED (not scripted): "You can pay with 《C》 instead of 《S》 ..." and "When
-- Glaciela Wezette enters the field, gain 《C》." (Crystals are not modelled)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Water", "any" },
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            local characters = ctx:count({ scope = "mine", kind = "Character" })
            if characters > 0 then target:deal_damage(2000 * characters) end
        end,
    },
}
