-- Ursula (3-073C): If you control [Card Name (Yang)], Ursula gains +3000
-- power.
-- Twin Wing Frenzy 《S》《土》《土》: Choose 1 Forward. Deal it 9000 damage.
-- You can only use this ability if you control [Card Name (Yang)].
return {
    power_grants = { { amount = 3000, scale = "self", control_name = "Yang" } },
    activated = {
        cp_cost = { "Earth", "Earth" },
        special_discard = true,
        condition = function(ctx) return ctx:controls_card_name("Yang") end,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(9000) end
        end,
    },
}
