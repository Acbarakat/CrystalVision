-- Cecil (20-075L): You can pay 《土》《水》 (instead of paying the CP cost) to cast
-- Cecil. If you do so, when Cecil enters the field, Cecil deals you 1 point of
-- damage.
-- Put Cecil into the Break Zone: Search for 1 [Card Name (Cecil)] with [Job
-- (Paladin)] and play it onto the field.
-- Tenebrous Blast 《S》《土》: Choose 1 Forward. Deal it 8000 damage.
-- BLOCKED (not scripted): "You can pay 《土》《水》 (instead of paying the CP
-- cost) to cast Cecil. If you do so, ... Cecil deals you 1 point of damage."
-- (needs an alternative casting cost)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx)
            local card = ctx:search({ name = "Cecil", job = "Paladin" })
            if card then ctx:play_card(card) end
        end,
    },
    activated2 = {
        cp_cost = { "Earth" },
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(8000) end
        end,
    },
}
