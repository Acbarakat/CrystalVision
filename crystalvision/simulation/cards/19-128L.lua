-- Warrior of Light (19-128L): You can only pay with CP produced by Backups to
-- cast Warrior of Light.
-- Haste First Strike Brave
-- When Warrior of Light enters the field due to your cast, activate all the
-- Backups you control. Draw 1 card.
-- 《ダル》: Choose 1 Forward. Deal it 5000 damage.
-- BLOCKED (not scripted): "You can only pay with CP produced by Backups to cast
-- Warrior of Light." (needs a payment restriction); "When Warrior of Light
-- enters the field due to your cast, ..." (cast and effect entry are not told
-- apart)
local FORWARD = { kind = "Forward" }
return {
    keywords = { "Haste", "First Strike", "Brave" },
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(5000) end
        end,
    },
}
