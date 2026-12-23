-- Luca (3-023C): The [Card Name (Palom)] you control gains +1000 power.
-- Lightning Brain Buster 《S》《火》《ダル》, dull 1 active [Card Name
-- (Rydia)]: Choose 1 Forward. Deal it 10000 damage.
return {
    power_grants = { { amount = 1000, card_name = "Palom" } },
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        special_discard = true,
        dull_character = "Rydia",
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(10000) end
        end,
    },
}
